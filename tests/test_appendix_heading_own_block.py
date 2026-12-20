"""A paragraph whose last wrapped line is just "Appendix." is body text, not the Appendix heading.

Real terminal headings start their own block or line group and must still end the body and the montages.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from p_accept.blind import RawPaper, blind_paper, render_blind_page_montages

FILLER = "\n\n".join(f"We evaluate the router on benchmark {i} and report accuracy {50 + i} percent. " * 3 for i in range(30))
WRAPPED = "Proofs of all lemmas and the full hyperparameter grid are deferred to the\n"


def _blind(tail: str) -> str:
    raw = (
        "Sparse Routing for Mixtures\n\nAbstract\nWe propose a router.\n\n1 Introduction\n" + FILLER
        + "\n\n" + tail + "\n\n4 Experiments\nThe router cuts training cost by 40 percent.\n\n5 Conclusion\n"
        "We conclude.\n\nReferences\n[1] A. Author. Some paper. 2020."
    )
    bp = blind_paper(RawPaper("p", "Sparse Routing for Mixtures", raw), "Paper_01", max_body_chars=70000, strict=True)
    return bp.blind_text


@pytest.mark.parametrize("word", ["Appendix.", "Appendix:"])
def test_wrapped_appendix_line_does_not_truncate_body(word: str) -> None:
    text = _blind(WRAPPED + word)
    assert "The router cuts training cost by 40 percent." in text
    assert "We conclude." in text
    assert "[1] A. Author" not in text


@pytest.mark.parametrize("heading", ["\n\nAppendix\n", "\nAppendix.\n", "\nAPPENDIX\n"])
def test_appendix_heading_on_its_own_still_truncates_body(heading: str) -> None:
    text = _blind("We conclude the main text here." + heading + "A Proofs\nTail material that must be removed.")
    assert "We conclude the main text here." in text
    assert "Tail material that must be removed." not in text


def _build_pdf(path: Path, page1_head: str) -> None:
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 90), "Sparse Routing for Mixtures", fontsize=16)
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 90), page1_head, fontsize=10)
    for i, y in enumerate(range(130, 300, 12)):
        p1.insert_text((72, y), f"The router keeps memory traffic low on line {i}.", fontsize=10)
    p1.draw_rect(pymupdf.Rect(150, 350, 450, 550), fill=(0.1, 0.1, 0.1))
    doc.new_page(width=612, height=792).draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.1, 0.1, 0.1))
    doc.save(path)
    doc.close()


@pytest.mark.parametrize("word", ["Appendix.", "appendix."])
def test_wrapped_appendix_line_does_not_stop_montages(tmp_path: Path, word: str) -> None:
    _build_pdf(tmp_path / "draft.pdf", WRAPPED + word)
    montages = render_blind_page_montages(tmp_path / "draft.pdf", tmp_path / "m", max_montages=1)
    assert len(montages) == 1
    w, h = Image.open(montages[0]).size
    assert w > h  # pages 1 and 2 side by side


def test_appendix_heading_block_still_stops_montages(tmp_path: Path) -> None:
    _build_pdf(tmp_path / "draft.pdf", "Appendix\nA Proofs of all lemmas")
    assert render_blind_page_montages(tmp_path / "draft.pdf", tmp_path / "m", max_montages=1) == []


def test_wrapped_references_line_does_not_truncate_v41_main_body() -> None:
    from p_accept.blind import split_body_and_technical_appendix

    raw = (
        "1 Introduction\n" + FILLER
        + "\n\nThe complete list is in the\nReferences.\n\n4 Experiments\nThe router cuts training cost by 40 percent.\n\n"
        + "References\n[1] A. Author. Some paper. 2020."
    )
    main_body, _app, _meta = split_body_and_technical_appendix(raw)
    assert "The router cuts training cost by 40 percent." in main_body
    assert "[1] A. Author" not in main_body


def test_wrapped_parenthetical_appendix_citation_does_not_split_main_body() -> None:
    from p_accept.blind import split_body_and_technical_appendix

    raw = (
        "1 Introduction\n" + FILLER
        + "\n\nWe evaluate across 42 pairs (protocol and Hull-bootstrap details:\n"
        + "Appendix C.3). We report Steps/Hull AUC across all controllers.\n\n"
        + "5.2 Main Results\nTable 2 confirms +1.07 pp gain.\n\n"
        + "8 Conclusion\nWe conclude.\n\n"
        + "References\n[1] A. Author. Some paper. 2025.\n\n"
        + "Appendix C.3: Protocol Details\nFull protocol equations here."
    )
    main_body, tech_app, _meta = split_body_and_technical_appendix(raw)
    assert "5.2 Main Results" in main_body
    assert "Table 2 confirms +1.07 pp gain." in main_body
    assert "8 Conclusion" in main_body
    assert "[1] A. Author" not in main_body
    assert "Appendix C.3: Protocol Details" in tech_app
    assert "Full protocol equations here." in tech_app
