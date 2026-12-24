"""Tests for anti-shortcut protocol guards, reference pool audit, and dashboard PDF reporting."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept.blind import RawPaper
from p_accept.cli import build_parser, main
from p_accept.pdf_report import build_report_html, render_report_pdf
from p_accept.protocol import (
    audit_reference_pool,
    build_protocol_receipt,
    validate_protocol_args,
)


def _make_pdf(path: Path, text: str, n_pages: int = 5) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i + 1}: {text}")
    doc.save(str(path))
    doc.close()
    return path


def test_web_ui_subcommand_removed() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["ui"])


def test_legacy_review_routes_disabled_in_cli(tmp_path: Path, capsys) -> None:
    from p_accept.cli import cmd_evaluate, cmd_rubric

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["rubric", "--candidate", "draft.pdf"])
    assert cmd_rubric(SimpleNamespace()) == 2
    assert "Disabled review route" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--candidate", "draft.pdf", "--venue", "ICLR", "--pipeline", "v1"])
    assert cmd_evaluate(SimpleNamespace(pipeline="v1", prompt_version="auto")) == 2
    assert "Disabled review route" in capsys.readouterr().err

    for legacy_pv in ("v3_full_veto", "v4_rubric", "v4_ruler", "v2_forensic"):
        with pytest.raises(SystemExit):
            parser.parse_args(["evaluate", "--candidate", "draft.pdf", "--venue", "ICLR", "--prompt-version", legacy_pv])
        assert cmd_evaluate(SimpleNamespace(pipeline="v2", prompt_version=legacy_pv)) == 2
        assert "Disabled review route" in capsys.readouterr().err


def test_skill_evaluate_example_uses_cli_mode_defaults() -> None:
    skill = Path(__file__).resolve().parents[1] / ".agents/skills/p-accept/SKILL.md"
    blocks = skill.read_text(encoding="utf-8").split("```bash\n")[1:]
    example = next(block.split("```")[0] for block in blocks if block.startswith("p-accept evaluate "))
    argv = shlex.split(example.replace("\\\n", " "))
    args = build_parser().parse_args(argv[1:])
    assert args.token_mode == "save"
    assert args.k is None and args.permutations is None
    assert validate_protocol_args(args) == []


def test_validate_protocol_args_flags_every_shortcut() -> None:
    standard = SimpleNamespace(
        k=10,
        permutations=3,
        pipeline="v2",
        ref_selection="topic_matched",
        no_vision=False,
        no_pairwise=False,
        no_swap_pairwise=False,
        joint_dims=False,
        no_noise_scaling=False,
        token_mode="standard",
    )
    assert validate_protocol_args(standard) == []

    shortcuts = SimpleNamespace(
        k=5,
        permutations=1,
        pipeline="v1",
        ref_selection="random",
        no_vision=True,
        no_pairwise=True,
        no_swap_pairwise=True,
        joint_dims=True,
        no_noise_scaling=True,
        token_mode="standard",
    )
    devs = validate_protocol_args(shortcuts)
    assert len(devs) == 9

    save_args = SimpleNamespace(
        k=None, permutations=None, pipeline="v2", ref_selection="topic_matched",
        no_vision=False, no_pairwise=False, no_swap_pairwise=False,
        joint_dims=False, no_noise_scaling=False, token_mode="save",
    )
    assert validate_protocol_args(save_args) == []
    assert validate_protocol_args(SimpleNamespace(**{**save_args.__dict__, "permutations": 1})) == []
    assert any("--permutations 0 < 1" in d for d in validate_protocol_args(SimpleNamespace(**{**save_args.__dict__, "permutations": 0})))
    min_args = SimpleNamespace(
        k=None, permutations=None, pipeline="v2", ref_selection="topic_matched",
        no_vision=False, no_pairwise=False, no_swap_pairwise=False,
        joint_dims=False, no_noise_scaling=False, token_mode="min",
    )
    assert validate_protocol_args(min_args) == []
    assert validate_protocol_args(SimpleNamespace(**{**min_args.__dict__, "permutations": 1})) == []
    min_too_small = SimpleNamespace(**{**min_args.__dict__, "k": 5})
    assert any("--k 5 < 6" in d for d in validate_protocol_args(min_too_small))


def test_cli_blocks_nonstandard_flags_without_permission(tmp_path, capsys) -> None:
    cand = _make_pdf(tmp_path / "cand.pdf", "Transformer attention accelerator quantization SRAM CIM", n_pages=6)
    rc = main(
        [
            "evaluate",
            "--candidate",
            str(cand),
            "--venue",
            "ISCA",
            "--year",
            "2027",
            "--k",
            "5",
            "--no-pairwise",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "PROTOCOL GUARD" in err
    assert "--k 5 < 10" in err
    assert "--no-pairwise" in err


def test_reference_pool_audit_catches_duplicates_short_self_and_offtopic(tmp_path) -> None:
    cand_pdf = _make_pdf(
        tmp_path / "cand.pdf",
        "Sparse transformer inference quantization hardware accelerator SRAM CIM dataflow latency energy",
        n_pages=8,
    )
    cand = RawPaper(
        paper_id="cand",
        title="Sparse Transformer Accelerator",
        raw_text="Sparse transformer inference quantization hardware accelerator SRAM CIM dataflow latency energy",
        source_path=str(cand_pdf),
    )

    refs: list[RawPaper] = []
    # 1. Self-match (exact same file)
    refs.append(RawPaper(paper_id="self_copy", title="Self", raw_text=cand.raw_text, source_path=str(cand_pdf)))
    # 2. Short 2-page non-paper
    short_pdf = _make_pdf(tmp_path / "short.pdf", "Workshop copyright frontmatter", n_pages=2)
    refs.append(RawPaper(paper_id="short_p", title="Short", raw_text="Workshop copyright frontmatter", source_path=str(short_pdf)))
    # 3. Duplicate pair (same bytes)
    dup_pdf = _make_pdf(
        tmp_path / "dup.pdf",
        "Quantization hardware accelerator for transformer inference SRAM dataflow efficiency",
        n_pages=6,
    )
    refs.append(RawPaper(paper_id="dup_1", title="Dup 1", raw_text="Quantization hardware accelerator for transformer inference SRAM dataflow efficiency", source_path=str(dup_pdf)))
    refs.append(RawPaper(paper_id="dup_2", title="Dup 2", raw_text="Quantization hardware accelerator for transformer inference SRAM dataflow efficiency", source_path=str(dup_pdf)))

    res = audit_reference_pool(cand, refs, required_k=10, ref_selection="topic_matched")
    assert len(res.valid_refs) == 1
    assert len(res.rejected_self_matches) == 1
    assert len(res.rejected_duplicates) == 1
    assert len(res.rejected_short_pdfs) == 1
    assert any("1/10" in i for i in res.issues)

    # Off-topic pool of 10 distinct long PDFs should fail same-field relevance check
    offtopic_refs = []
    for i in range(10):
        txt = f"Medieval botanical taxonomy orchid petal pollination soil agriculture cultivar{i}"
        p = _make_pdf(tmp_path / f"off_{i}.pdf", txt, n_pages=6)
        offtopic_refs.append(RawPaper(paper_id=f"off_{i}", title=f"Botany {i}", raw_text=txt, source_path=str(p)))
    res_off = audit_reference_pool(cand, offtopic_refs, required_k=10, ref_selection="topic_matched")
    assert len(res_off.valid_refs) == 10
    assert res_off.low_relevance is True


def test_pdf_report_renderer_chrome_and_matplotlib_and_override_banner(tmp_path) -> None:
    sample_json = Path("examples/example_report_ICLR2025_Oral.json")
    payload = json.loads(sample_json.read_text(encoding="utf-8"))
    payload["protocol_audit"] = build_protocol_receipt(
        deviations=["--k 6 < 10"],
        override_reason="User requested quick 6-peer check",
        k_refs=6,
        permutations=3,
        pipeline="v2.5",
        ref_selection="topic_matched",
        ref_source="local:refs",
        ref_year=2025,
        vision=True,
        independent_dims=True,
        pairwise=True,
        bidirectional_pairwise=True,
        noise_scaling=True,
        blinding_audit_passed=True,
    )

    html = build_report_html(payload)
    assert "Non-Standard Protocol Override" in html
    assert "User requested quick 6-peer check" in html
    expected_pct = f"{float(payload['calibration']['p_accept']) * 100.0:.1f}%"
    assert expected_pct in html

    # Test pure-Python matplotlib fallback explicitly
    pdf_mpl = tmp_path / "report_mpl.pdf"
    eng_mpl = render_report_pdf(payload, pdf_mpl, engine="matplotlib")
    assert eng_mpl == "matplotlib"
    assert pdf_mpl.exists() and pdf_mpl.read_bytes().startswith(b"%PDF-")

    # Test CLI render-pdf (auto selects Chrome when installed, else matplotlib)
    in_json = tmp_path / "in.json"
    in_json.write_text(json.dumps(payload), encoding="utf-8")
    out_pdf = tmp_path / "report_auto.pdf"
    rc = main(["render-pdf", str(in_json), "--out", str(out_pdf)])
    assert rc == 0
    assert out_pdf.exists() and out_pdf.read_bytes().startswith(b"%PDF-")
    doc = pymupdf.open(str(out_pdf))
    assert len(doc) >= 2
    doc.close()

    # Test Chinese (--lang zh) PDF rendering
    html_zh = build_report_html(payload, lang="zh")
    assert "评审概览卡" in html_zh
    assert "强烈推荐" in html_zh
    assert "多维度同行站位" in html_zh
    out_pdf_zh = tmp_path / "report_zh.pdf"
    rc_zh = main(["render-pdf", str(in_json), "--lang", "zh", "--out", str(out_pdf_zh)])
    assert rc_zh == 0
    assert out_pdf_zh.exists() and out_pdf_zh.read_bytes().startswith(b"%PDF-")



def test_peer_sidecar_flows_to_receipt_markdown_and_bilingual_html(tmp_path, monkeypatch):
    from p_accept.fetchers import load_local_pdf_dir
    from p_accept.presets import download_preset_peers, read_peer_provenance
    from p_accept.report import format_report_markdown

    sources = {
        "official.pdf": ("Official PDF", "官方录用版", "official_proceedings"),
        "verified.pdf": ("arXiv Verified", "arXiv 录用核验版", "arxiv_venue_verified"),
        "preprint.pdf": ("arXiv Preprint", "arXiv 预印本", "arxiv_preprint"),
        "local.pdf": ("Local PDF", "本地 PDF", "local_pdf"),
    }
    page_texts = {
        "official": "Dynamic branch prediction design and hardware pipeline optimization",
        "verified": "Memory scheduling queues and crossbar synchronization",
        "preprint": "Microarchitectural power analysis using simulation traces",
        "local": "Cache coherence directory compression and interconnect routing",
    }
    for peer, text in page_texts.items():
        _make_pdf(tmp_path / f"{peer}.pdf", text, n_pages=8)

    from p_accept import presets

    def request(url, timeout):
        if url.endswith("official.pdf"):
            return (tmp_path / "official.pdf").read_bytes()
        peer = "verified" if url.endswith("2601.00001.pdf") else "preprint"
        return (tmp_path / f"{peer}.pdf").read_bytes()

    def resolve(title, **kwargs):
        verified = title == "Verified"
        return {
            "pdf_url": f"https://arxiv.org/pdf/2601.0000{1 if verified else 2}.pdf",
            "provenance": "arxiv_venue_verified" if verified else "arxiv_preprint",
            "arxiv_version": "v2",
        }

    monkeypatch.setattr(presets, "_read_url", request)
    monkeypatch.setattr(presets, "resolve_arxiv_pdf_by_title", resolve)
    download_preset_peers({"venue": "ISCA", "year": 2026}, [
        {"id": "official", "title": "Official", "pdf_url": "https://publisher.example/official.pdf"},
        {"id": "verified", "title": "Verified"},
        {"id": "preprint", "title": "Preprint"},
    ], k=3, cache_dir=tmp_path)
    refs = load_local_pdf_dir(tmp_path, venue="ISCA")
    pool = audit_reference_pool(
        RawPaper("draft", "Draft", "A study of parallel data structures"),
        refs, required_k=4, peer_provenance=read_peer_provenance(tmp_path),
    )
    receipt = build_protocol_receipt(
        deviations=[], override_reason="Four peers for the report test", k_refs=4,
        permutations=3, pipeline="v2", ref_selection="topic_matched", ref_source="local:refs",
        ref_year=2026, vision=True, independent_dims=True, pairwise=False,
        bidirectional_pairwise=False, noise_scaling=True, blinding_audit_passed=True, pool_audit=pool,
    )
    assert receipt["provenance_counts"] == {source: 1 for _, _, source in sources.values()}
    for peer in receipt["references"]:
        filename = Path(peer["source_path"]).name
        assert peer["provenance"] == sources[filename][2]
        if filename == "local.pdf":
            assert peer["source_url"] is None
        else:
            assert peer["source_url"] == read_peer_provenance(tmp_path)[filename]["source_url"]

    payload = json.loads(Path("examples/example_report_ICLR2025_Oral.json").read_text(encoding="utf-8"))
    payload["protocol_audit"] = receipt
    markdown = format_report_markdown(
        "Draft", "ISCA", SimpleNamespace(**payload["ranking"]), payload["calibration"],
        payload["dossier"], protocol_audit=receipt,
    )
    english = build_report_html(payload, lang="en")
    chinese = build_report_html(payload, lang="zh")
    assert "| Source |" in markdown
    for en, zh, _ in sources.values():
        assert f"| {en} |" in markdown
        assert f"{en} 1" in markdown
        assert f"{en} 1" in english
        assert f"{zh} 1" in chinese


def test_blind_preserves_latex_fractions_and_head_tail_and_damped_core() -> None:
    from p_accept.blind import blind_paper
    from p_accept.ranking import ComparativeRankResult

    # 1. Stacked LaTeX fraction denominators (lone "2" on its own line) must survive blinding.
    body = (
        "Abstract\nWe prove optimal scale learnability.\n\n"
        "1 Introduction\nThere exists f in F satisfying\n"
        "f(x_i) >= r_i + gamma\n2\nif b_i = +1, and f(x_i) <= r_i - gamma\n2\nif b_i = -1.\n\n"
        + ("Proof step details. " * 250)
        + "\n\n5 Concluding Proof\nTherefore Theorem 1 holds with tight sample complexity.\n"
    )
    bp = blind_paper(RawPaper("math_1", "Optimal Scale", body), "Paper_01", max_body_chars=1200)
    assert "f(x_i) >= r_i + gamma\n2\nif b_i = +1" in bp.blind_text
    assert "[... middle section omitted due to uniform cohort character budget" in bp.blind_text
    assert "Therefore Theorem 1 holds with tight sample complexity." in bp.blind_text

    # 2. Damped r_min_core prevents a single weak axis from double-tanking a standout paper,
    #    while still penalizing papers weak on 2+ core axes.
    rk_single_weak = ComparativeRankResult(
        candidate_key="C",
        model="m",
        k_refs=10,
        n_permutations=3,
        dim_percentiles={"novelty": 1.0, "methodology": 0.9, "experiments": 0.0, "clarity": 0.9, "veto_resistance": 0.85, "overall": 0.9},
        dim_mean_ranks={"novelty": 1.0, "methodology": 2.0, "experiments": 11.0, "clarity": 2.0, "veto_resistance": 2.5, "overall": 2.0},
        pl_theta_candidate=0.5,
        pl_margin=0.4,
        rel_score_candidate=8.0,
        rel_score_ref_mean=5.5,
        rel_score_ref_std=1.5,
        rel_score_z=1.6,
        perm_std_overall=0.0,
    )
    assert abs(rk_single_weak.feature_dict_v2()["r_min_core"] - 0.45) < 1e-6

    rk_multi_weak = ComparativeRankResult(
        candidate_key="C2",
        model="m",
        k_refs=10,
        n_permutations=3,
        dim_percentiles={"novelty": 0.2, "methodology": 0.2, "experiments": 0.2, "clarity": 0.8, "veto_resistance": 0.2, "overall": 0.2},
        dim_mean_ranks={"novelty": 9.0, "methodology": 9.0, "experiments": 9.0, "clarity": 3.0, "veto_resistance": 9.0, "overall": 9.0},
        pl_theta_candidate=-0.5,
        pl_margin=-0.5,
        rel_score_candidate=4.0,
        rel_score_ref_mean=6.0,
        rel_score_ref_std=1.5,
        rel_score_z=-1.3,
        perm_std_overall=0.0,
    )
    assert abs(rk_multi_weak.feature_dict_v2()["r_min_core"] - 0.20) < 1e-6
