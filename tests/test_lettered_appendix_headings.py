"""Appendix headings that PyMuPDF extracts as the section letter alone on its line ("A\nImplementation Details")."""

from __future__ import annotations

import pytest

from p_accept.blind import _is_non_technical_header, split_body_and_technical_appendix

INTRO = "We study sparse neural routing and evaluate latency across hardware accelerators. " * 25
REFERENCE = "Jane Doe and John Smith. 2024. Routing at scale. In Proceedings of ACL, pages 1-10."
APPENDIX_A = "A\nImplementation Details\nWe train for 10 epochs."


def _appendix(after_references: str, *, newline: str = "\n") -> str:
    raw = (
        f"Sparse Routing Study\n\nAbstract\nWe propose a router.\n\n1 Introduction\n{INTRO}\n\n"
        f"References\n\n{REFERENCE}\n\n{after_references}"
    )
    _main, appendix, _meta = split_body_and_technical_appendix(raw.replace("\n", newline))
    return appendix.replace("\r\n", "\n")


def test_letter_line_headings_open_the_appendix() -> None:
    appendix = _appendix(f"{APPENDIX_A}\n\nA.1\nDatasets\nWe use three corpora.\n\nB\nAdditional Results\nAccuracy rises.")
    assert "We train for 10 epochs." in appendix
    assert "We use three corpora." in appendix
    assert "Accuracy rises." in appendix
    assert "Routing at scale" not in appendix


def test_digit_leading_and_long_titles_open_sections() -> None:
    long_title = "Ablations on the Number of Routing Experts, the Capacity Factor and the Load-Balancing Loss Weight"
    appendix = _appendix(
        "A\n3D Reconstruction Details\nMeshes are fused.\n\nB\nBroader Impacts\nThe router saves energy.\n\n"
        f"C\n{long_title}\nWe vary each factor."
    )
    assert "Meshes are fused." in appendix
    assert "We vary each factor." in appendix
    assert "The router saves energy." not in appendix
    assert "Routing at scale" not in appendix


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("blank_line", ["", "   ", "\t"])
def test_crlf_and_whitespace_only_blank_lines(newline: str, blank_line: str) -> None:
    raw_tail = f"Wei Chen. 2023. Load balancing. In Proceedings of ICML.\n{blank_line}\n{APPENDIX_A}"
    appendix = _appendix(raw_tail, newline=newline)
    assert "We train for 10 epochs." in appendix
    assert "Load balancing" not in appendix


@pytest.mark.parametrize("indent", ["  ", "\t"])
def test_indented_initial_inside_a_reference_is_not_a_heading(indent: str) -> None:
    appendix = _appendix(f"Jane\n{indent}K\nDoe and Ann Lee. Routing again. Preprint.\n\n{APPENDIX_A}")
    assert "We train for 10 epochs." in appendix
    assert "Routing again" not in appendix


@pytest.mark.parametrize(
    "fragment",
    [
        "M.\nZhang. 2024. Sparse experts revisited. arXiv preprint arXiv:2401.00001.",
        "A\nUnified Framework for Routing and\nScheduling. In Proceedings of NeurIPS, pages 5-9.\n\n"
        "Wei Chen. 2023. Load balancing. In Proceedings of ICML.",
        "M.\nZhang (2024). Sparse experts revisited. ICML.\n\nW. Chen (2023). Load balancing. NeurIPS.",
        "M.\nZhang, 2024. Sparse experts revisited. In ICML.",
    ],
)
def test_reference_entry_split_at_a_block_boundary_stays_dropped(fragment: str) -> None:
    appendix = _appendix(f"{fragment}\n\n{APPENDIX_A}")
    assert "We train for 10 epochs." in appendix
    assert "Sparse experts revisited" not in appendix
    assert "Load balancing" not in appendix


@pytest.mark.parametrize(
    "opening",
    [
        "A\nAdditional Related Work and Baselines\nWe compare with X (arXiv:2301.00001) and Y (arXiv:2302.00002).",
        "A\nDataset Sources\nWe use corpora from the Proceedings of ACL and the Proceedings of EMNLP.",
        "A\nDataset Sources\nCorpus one follows Smith et al., 2023. Corpus two follows Lee et al., 2024.",
    ],
)
def test_appendix_that_opens_by_citing_papers_is_kept(opening: str) -> None:
    appendix = _appendix(f"{opening}\n\nB\nAdditional Results\nAccuracy rises.")
    assert opening.split("\n")[2] in appendix
    assert "Accuracy rises." in appendix
    assert "Routing at scale" not in appendix


@pytest.mark.parametrize(
    "artifact_sections",
    [
        "A\nAbstract\nThe artifact holds scripts.\n\nB\nInstallation\nRun make.\n\nC\nExperiment workflow\nRun all.",
        "A.1\nAbstract\nThe artifact holds scripts.\n\nA.4\nInstallation\nRun make.\n\nA.5 Experiment workflow\nRun all.",
    ],
)
def test_artifact_appendix_subsections_stay_dropped(artifact_sections: str) -> None:
    appendix = _appendix(f"{APPENDIX_A}\n\nArtifact Appendix\n\n{artifact_sections}")
    assert "We train for 10 epochs." in appendix
    for text in ("The artifact holds scripts.", "Run make.", "Run all."):
        assert text not in appendix


def test_lettered_lines_inside_the_paper_checklist_stay_dropped() -> None:
    appendix = _appendix(
        f"{APPENDIX_A}\n\nNeurIPS Paper Checklist\n1. Claims\nQuestion: Do the claims match the results?\n\n"
        "B\nAnswer Guidelines\nThe answer NA means that the paper has no limitation.\n\nC.1\nJustification\nSee Section 3."
    )
    assert "We train for 10 epochs." in appendix
    assert "The answer NA means" not in appendix
    assert "See Section 3." not in appendix


@pytest.mark.parametrize(
    "sections",
    [
        "A. Proofs\nWe prove Theorem 1.\n\nB. Experimental Setup\nWe use three corpora.",
        "A\nProofs\nWe prove Theorem 1.\n\nB\nExperimental Setup\nWe use three corpora.",
    ],
)
def test_appendix_after_the_paper_checklist_is_kept(sections: str) -> None:
    appendix = _appendix(
        "NeurIPS Paper Checklist\n1. Claims\nQuestion: Do the claims match the results?\nAnswer: [Yes]\n\n" + sections
    )
    assert "We prove Theorem 1." in appendix
    assert "We use three corpora." in appendix
    assert "Do the claims match" not in appendix


def test_numbered_artifact_appendix_ends_at_the_next_section() -> None:
    appendix = _appendix(
        f"{APPENDIX_A}\n\nD\nArtifact Appendix\nThe artifact holds scripts.\n\nD.1\nInstallation\nRun make.\n\n"
        "E\nAdditional Results\nAccuracy rises."
    )
    assert "We train for 10 epochs." in appendix
    assert "Accuracy rises." in appendix
    assert "The artifact holds scripts." not in appendix
    assert "Run make." not in appendix


@pytest.mark.parametrize("dropped_heading", ["D\nBroader Impacts", "Appendix D: Broader Impact"])
def test_subsections_of_a_dropped_section_stay_dropped(dropped_heading: str) -> None:
    appendix = _appendix(
        f"{APPENDIX_A}\n\n{dropped_heading}\nThe router saves energy.\n\nD.1\nDual-Use Risks\nIt could be misused.\n\n"
        "D.1.2\nMitigation\nWeights are released gradually.\n\nE\nAdditional Results\nAccuracy rises by 2 points."
    )
    assert "We train for 10 epochs." in appendix
    assert "Accuracy rises by 2 points." in appendix
    for text in ("The router saves energy.", "It could be misused.", "Weights are released gradually."):
        assert text not in appendix


def test_subsections_of_a_dropped_subsection_stay_dropped() -> None:
    appendix = _appendix(
        "A\nExtended Discussion\nWe discuss routing.\n\nA.2\nBroader Impact\nThe router saves energy.\n\n"
        "A.2.1\nDual-Use Risks\nIt could be misused.\n\nA.3\nMore Results\nAccuracy rises."
    )
    assert "We discuss routing." in appendix
    assert "Accuracy rises." in appendix
    assert "The router saves energy." not in appendix
    assert "It could be misused." not in appendix


@pytest.mark.parametrize("header", ["D.1.2\nBroader Impact", "D.1.2 Broader Impact", "Appendix D.1.2: Broader Impact"])
def test_multi_level_numbers_are_stripped_before_matching(header: str) -> None:
    assert _is_non_technical_header(header)
