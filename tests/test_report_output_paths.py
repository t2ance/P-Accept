"""Report files must never replace the input manuscript."""

import json

import pymupdf
import pytest

from p_accept import cli


@pytest.mark.parametrize("out", ["draft.pdf", "draft.md", "draft.json"])
def test_evaluate_protects_candidate_pdf_before_writing_any_report(tmp_path, monkeypatch, capsys, out):
    monkeypatch.chdir(tmp_path)
    draft = tmp_path / "draft.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 100), "Short manuscript")
        doc.save(draft)
    original = draft.read_bytes()
    args = ["evaluate", "--candidate", str(draft), "--venue", "ICLR", "--main-page-limit", "9", "--out", out]

    assert cli.main(args) == 2
    assert "--out" in capsys.readouterr().err
    assert draft.read_bytes() == original
    assert list(tmp_path.iterdir()) == [draft]

    # The page-limit report can still use that stem if no PDF will be written.
    assert cli.main([*args, "--no-pdf"]) == 0
    assert draft.read_bytes() == original
    assert draft.with_suffix(".md").is_file()
    assert json.loads(draft.with_suffix(".json").read_text())["calibration"]["page_limit_rejected"]


@pytest.mark.parametrize("output", ["draft.pdf", "review.pdf", "alias.md"])
def test_markdown_and_link_collisions_stop_before_peer_fetch(tmp_path, monkeypatch, capsys, output):
    monkeypatch.chdir(tmp_path)
    draft = tmp_path / "draft.md"
    draft.write_text("# My manuscript")
    if output == "review.pdf":
        (tmp_path / "review.json").hardlink_to(draft)
    elif output == "alias.md":
        (tmp_path / "alias.md").symlink_to(draft)
    monkeypatch.setattr(cli, "fetch_venue_references", lambda **kw: pytest.fail("Fetched peers"))

    assert cli.main(["evaluate", "--candidate", "draft.md", "--venue", "ICLR", "--out", output, "--no-pdf"]) == 2
    assert "overwrite" in capsys.readouterr().err
    assert draft.read_text() == "# My manuscript"


@pytest.mark.parametrize("folder, extra", [(".", []), ("archive", []), (".", ["--out", "draft.json"])])
def test_render_pdf_preserves_manuscript_and_json(tmp_path, monkeypatch, capsys, folder, extra):
    monkeypatch.chdir(tmp_path)
    report = tmp_path / folder / "draft.json"
    report.parent.mkdir(exist_ok=True)
    report.with_suffix(".pdf").write_bytes(b"manuscript")
    report.write_text(json.dumps({"candidate": "draft.pdf"}))
    monkeypatch.setattr("p_accept.pdf_report.render_report_pdf", lambda *a, **kw: pytest.fail("Rendered PDF"))

    assert cli.main(["render-pdf", str(report), *extra]) == 2
    assert "--out" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--out", "draft.pdf"]])
def test_render_pdf_checks_both_locations_for_relative_candidate(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "archive"
    archive.mkdir()
    (tmp_path / "draft.pdf").write_bytes(b"working copy")
    (archive / "draft.pdf").write_bytes(b"archived copy")
    (archive / "draft.json").write_text(json.dumps({"candidate": "draft.pdf"}))
    monkeypatch.setattr("p_accept.pdf_report.render_report_pdf", lambda *a, **kw: pytest.fail("Rendered PDF"))

    assert cli.main(["render-pdf", "archive/draft.json", *extra]) == 2
    assert (tmp_path / "draft.pdf").read_bytes() == b"working copy"
    assert (archive / "draft.pdf").read_bytes() == b"archived copy"
