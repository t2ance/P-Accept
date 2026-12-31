"""Wrapped reference entries should stay outside the blinded technical appendix."""

import pytest

from p_accept.blind import RawPaper, blind_paper


@pytest.mark.parametrize(
    "entry, unexpected",
    [
        (
            "J.\nDoe, John Smith, and Sarah Jones.\n2024. Routing at scale.\nIn Proceedings of ACL, pages 1-10.",
            "Sarah Jones",
        ),
        (
            "M.\nZhang and Paul Jones.\n(2024). Cross-validation in practice. JMLR.",
            "Cross-validation in practice",
        ),
        (
            "J.\nDoe and John\nSmith. 2024. Routing at scale.\nJournal of Systems.",
            "Journal of Systems",
        ),
        (
            "A\nUnified Framework for Routing and\nScheduling in Large Neural Networks.\nIn Proceedings of ACL, pages 1-10.",
            "Unified Framework for Routing",
        ),
        (
            "M.\nJones, A. and P. Thomas,\n2024. Routing at scale.\nJournal of Systems.\n\n"
            "V. Example. 2023. Efficient Routing, 121–140.",
            "Efficient Routing",
        ),
    ],
    ids=["wrapped-year", "parenthesized-year", "wrapped-authors", "multi-line-title", "subsequent-reference"],
)
def test_wrapped_bibliography_stays_out_of_evaluator_input(entry: str, unexpected: str) -> None:
    raw = (
        "Performance study\n\nAbstract\nWe propose a router.\n\n1 Introduction\n"
        + "We study sparse neural routing and evaluate latency across hardware accelerators. " * 25
        + "\n\nReferences\n\nJane Doe and John Smith. 2024. Routing at scale. In Proceedings of ACL, pages 1-10.\n\n"
        + entry
        + "\n\nB\nAdditional Results\nWe follow Jones et al. (2024). Accuracy rises."
    )
    paper = RawPaper("p1", "Performance study", raw)
    result = blind_paper(paper, "P1", preserve_technical_appendix=True, strict=True)
    assert result.audit_passed
    assert "Accuracy rises." in result.blind_text
    assert unexpected not in result.blind_text
