"""Acknowledgment headings used by common templates must end the blinded body."""

from __future__ import annotations

import pytest

from p_accept.blind import RawPaper, blind_paper, split_body_and_technical_appendix

ACK_BODY = "This work was supported by NSF grant IIS-2045678. We thank the CRFM group for compute."
FILLER = "\n\n".join(f"We study sparse attention on benchmark {i}. " * 6 for i in range(20))


@pytest.mark.parametrize(
    "ack",
    [
        "Acknowledgments and Disclosure of Funding\n" + ACK_BODY,  # NeurIPS \begin{ack}
        "Acknowledgments. " + ACK_BODY,  # run-in \paragraph{Acknowledgments.}
        "Acknowledgements: " + ACK_BODY,
        "Acknowledgments\n" + ACK_BODY,
    ],
)
def test_acknowledgment_section_is_stripped(ack: str) -> None:
    raw = (
        "A Paper Title About Sparse Attention\nJane Q Public\n\nAbstract\nWe propose a method.\n\n"
        "1 Introduction\n" + FILLER + "\n\n6 Conclusion\nWe conclude.\n\n" + ack
        + "\n\nReferences\n[1] A. Author. Some paper. 2020."
    )
    bp = blind_paper(
        RawPaper("p", "A Paper Title About Sparse Attention", raw), "Paper_01", max_body_chars=70000, strict=True
    )
    assert "We conclude." in bp.blind_text
    assert "NSF grant" not in bp.blind_text
    assert "CRFM" not in bp.blind_text


def test_long_appendix_does_not_bypass_acknowledgments_and_references_stripping() -> None:
    body_para = "We analyze sparse routing efficiency across large benchmarks with detailed ablations. "
    long_body = "\n\n".join(body_para * 6 for _ in range(36))  # ~18k chars
    references = "\n".join(
        f"[{i}] A. Researcher and B. Colleague. Title of referenced paper number {i}. Journal of ML, 2024."
        for i in range(1, 260)
    )  # ~25k chars
    appendix_body = "\n\n".join(
        f"Lemma {i}: Proof step showing convergence rate bound holds under Lipschitz smoothness."
        for i in range(1, 860)
    )  # ~75k chars
    full_body = (
        "1 Introduction\n" + long_body + "\n\n6 Conclusion\nWe conclude the main results.\n\n"
        "Acknowledgments\n" + ACK_BODY + "\n\n"
        "References\n" + references + "\n\n"
        "Appendix A\nExtended Proof Details\n" + appendix_body
    )
    main_body, tech_app, meta = split_body_and_technical_appendix(full_body)
    assert meta["appendix_available"] is True
    assert "We conclude the main results." in main_body
    assert "NSF grant" not in main_body
    assert "CRFM" not in main_body
    assert "Title of referenced paper" not in main_body
    assert "Lemma 1:" in tech_app
    assert "NSF grant" not in tech_app
    assert "Title of referenced paper" not in tech_app

    raw = "A Paper Title About Sparse Routing\nJane Q Public\n\nAbstract\nWe propose a method.\n\n" + full_body
    bp = blind_paper(
        RawPaper("p_long", "A Paper Title About Sparse Routing", raw),
        "Paper_02",
        max_body_chars=70000,
        strict=True,
    )
    assert bp.audit_passed
    assert "We conclude the main results." in bp.blind_text
    assert "NSF grant" not in bp.blind_text
    assert "CRFM" not in bp.blind_text
    assert "Title of referenced paper" not in bp.blind_text
