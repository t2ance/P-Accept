"""`p-accept figures --review`: the model-assisted checklist, the selection rules and the reports.

The model is always a scripted stand-in, so the tests run offline and give the same result every time.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from p_accept.cli import build_parser, main
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.figure_report import _category_cells, build_figures_html, format_review_markdown
from p_accept.figure_review import CHECKS, PAPER_CHECKS, apply_review, figures_in_scope, parse_answers, prompt_text, run_review
from p_accept.figures import check_figures
from p_accept.resources import bundled_path

PARAGRAPH = "The router sends each patch token to one of three paths according to a learned score. " * 4


def _figure_page(doc: pymupdf.Document, number: int, *, text_size: float = 9, colors: tuple[str, ...] = ()) -> None:
    """A page with one drawn figure and its caption."""
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(pymupdf.Rect(72, 72, 540, 160), PARAGRAPH, fontsize=10)
    page.draw_rect(pymupdf.Rect(100, 200, 500, 380), color=(0, 0, 0), width=1)
    page.draw_line((110, 370), (490, 210), color=(0.1, 0.3, 0.6), width=1.5)
    for row, color in enumerate(colors):
        rgb = tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
        page.draw_line((110, 215 + 8 * row), (490, 225 + 8 * row), color=rgb, width=1.5)
    page.insert_text((120, 300), "tick-labels-and-legend", fontsize=text_size)
    page.insert_text((100, 400), f"Figure {number}: Accuracy against cost for router {number}.", fontsize=9)


def _paper(tmp_path: Path, pages: list[dict[str, Any]], *, references_after: int | None = None) -> Path:
    doc = pymupdf.open()
    for index, options in enumerate(pages, start=1):
        _figure_page(doc, index, **options)
        if references_after == index:
            doc.new_page(width=612, height=792).insert_text((72, 90), "References", fontsize=12)
    path = tmp_path / "draft.pdf"
    doc.save(path)
    doc.close()
    return path


def _answer(
    numbers: list[int],
    problems: dict[int, dict[str, tuple[str, str]]] | None = None,
    roles: dict[int, str] | None = None,
    **paper_level: dict[str, Any],
) -> dict[str, Any]:
    """One pass of model answers: everything `ok` except the listed problems, given as {figure: {code: (evidence, fix)}}."""
    problems, roles = problems or {}, roles or {}
    figures = []
    for number in numbers:
        checks = {code: {"status": "ok", "evidence": "", "fix": ""} for code in CHECKS}
        for code, (evidence, fix) in problems.get(number, {}).items():
            checks[code] = {"status": "problem", "evidence": evidence, "fix": fix}
        figures.append({"num": number, "role": roles.get(number, "result_plot"), "one_line": f"Router {number} is cheaper at equal accuracy.", "strength": "Clear axes.", "checks": checks})
    levels = {code: {"status": "ok", "evidence": "", "fix": ""} for code in PAPER_CHECKS}
    levels.update(paper_level)
    return {"paper": "candidate", "figures": figures, "paper_level": levels}


class _ScriptedVision(BaseOfflineEvaluator):
    """Returns the scripted answers in turn and records what it was sent."""

    provider = "mock"
    model = "mock-vision"
    supports_vision = True

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers = answers
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> EvalResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt, "images": [Path(p) for p in kwargs.get("image_paths") or []]})
        answer = self.answers[min(len(self.calls), len(self.answers)) - 1]
        return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=copy.deepcopy(answer))


class _TextOnly(_ScriptedVision):
    supports_vision = False


def test_prompt_ships_with_every_check_and_the_answer_language() -> None:
    assert bundled_path("prompts", "figure_review_v1.md").is_file()
    english, chinese = prompt_text("en"), prompt_text("zh")
    for code in (*CHECKS, *PAPER_CHECKS):
        assert f"**{code} " in english
    assert "{language}" not in english and "in English, each under 30 words" in english
    assert "in Simplified Chinese, each under 60 characters" in chinese


def test_answers_with_a_wrong_shape_are_rejected_and_unsupported_problems_are_dropped() -> None:
    good = _answer([1, 2], {1: {"C6": ('The legend says "basline".', "Correct the spelling.")}})
    assert parse_answers(good, [1, 2])["figures"][0]["checks"]["C6"]["status"] == "problem"
    assert parse_answers(parse_answers(good, [1, 2]), [1, 2]) == parse_answers(good, [1, 2])  # a cached answer stays valid

    with pytest.raises(ValueError, match="no entry for figure"):
        parse_answers(_answer([1]), [1, 2])
    wrong_status = _answer([1])
    wrong_status["figures"][0]["checks"]["A3"]["status"] = "maybe"
    with pytest.raises(ValueError, match="Figure 1, check A3"):
        parse_answers(wrong_status, [1])
    wrong_role = _answer([1])
    wrong_role["figures"][0]["role"] = "diagram"
    with pytest.raises(ValueError, match="role must be one of"):
        parse_answers(wrong_role, [1])

    # A problem the model cannot point to is not a finding, and merging needs at least two figures.
    vague = _answer([1, 2], {1: {"A8": ("", "Tighten the layout.")}}, P2={"status": "problem", "figures": [2], "evidence": "Same plot.", "fix": "Merge."})
    parsed = parse_answers(vague, [1, 2])
    assert parsed["figures"][0]["checks"]["A8"] == {"status": "unclear", "evidence": "", "fix": ""}
    assert parsed["paper_level"]["P2"]["status"] == "unclear" and parsed["paper_level"]["P2"]["figures"] == []


def test_scope_first_main_and_all(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}, {}, {}], references_after=2)  # Figure 3 comes after the reference list
    result = check_figures(pdf)
    with pymupdf.open(str(pdf)) as doc:
        assert [f["number"] for f in figures_in_scope(result, doc, "first")] == [1]
        assert [f["number"] for f in figures_in_scope(result, doc, "main")] == [1, 2]
        assert [f["number"] for f in figures_in_scope(result, doc, "all")] == [1, 2, 3]


def test_at_most_five_findings_per_figure_with_a_place_for_layout_and_tips_apart(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{"text_size": 4.5}, {}])  # Figure 1 has a measured "fix": lettering under 5 pt
    result = check_figures(pdf)
    note = ("Seen in panel (a).", "Change it.")
    answer = _answer(
        [1, 2],
        {
            1: {code: note for code in ("C6", "S1", "C2", "C5", "C4", "A6", "C8", "A8", "A10")},
            2: {code: note for code in ("C4", "C8", "A7", "A8")},
        },
    )
    apply_review(result, [parse_answers(answer, [1, 2])], scope="all", model="mock:vision")

    first = result["figures"][0]["review"]
    # Fixes first, then advice in priority order; the last place goes to the layout finding (A6) instead of C5.
    assert [item["code"] for item in first["shown"]] == ["C6", "small_text", "S1", "C2", "A6"]
    assert [item["level"] for item in first["shown"]] == ["fix", "fix", "fix", "advice", "advice"]
    assert [item["code"] for item in first["tips"]] == ["A8", "A10"]  # tips never take one of the five places
    assert [item["code"] for item in first["left_out"]] == ["C5", "C4", "C8"]  # kept, so that the report can unfold them
    second = result["figures"][1]["review"]
    assert [item["code"] for item in second["shown"]] == ["C4"]
    assert [item["code"] for item in second["tips"]] == ["A7", "A8"] and [item["code"] for item in second["left_out"]] == ["C8"]

    # What to change first: by the number of figures with a fix, then with advice; tips never.
    assert result["review"]["top"][0] == {"code": "C6", "level": "fix", "figures": [1]}
    assert [item["code"] for item in result["review"]["top"]] == ["C6", "small_text", "S1", "C2", "C4"]
    assert result["model_calls"] == 1 and result["part_of_p_accept"] is False


def test_main_body_comes_before_the_appendix_in_what_to_change_first(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}, {}, {}], references_after=2)
    result = check_figures(pdf)
    note = ("Seen in panel (a).", "Change it.")
    answer = _answer([1, 2, 3], {1: {"C2": note}, 3: {"S1": note, "C2": note}})
    apply_review(result, [parse_answers(answer, [1, 2, 3])], scope="all", appendix=[3])

    # Advice on a figure of the main body outranks a fix that only concerns the appendix.
    assert result["review"]["top"] == [{"code": "C2", "level": "advice", "figures": [1, 3]}, {"code": "S1", "level": "fix", "figures": [3]}]
    assert result["review"]["appendix"] == [3]
    report = format_review_markdown(result)
    assert "1. **not understandable from figure and caption alone.** Figure 1; in the appendix: Figure 3" in report
    assert "2. **the same thing is drawn differently.** in the appendix: Figure 3" in report
    assert "| 3 | 4 (appendix) | results plot |" in report


def test_first_figure_as_a_results_plot_is_a_tip_only_when_no_figure_explains_the_method(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}, {}])
    opening = {1: {"C1": ("Figure 1 is a bar chart of results.", "Open with a sketch of the method.")}}

    followed_by_method = check_figures(pdf)
    apply_review(followed_by_method, [parse_answers(_answer([1, 2], opening, roles={2: "overview"}), [1, 2])], scope="all")
    review = followed_by_method["figures"][0]["review"]
    assert review["shown"] == [] and review["tips"] == [] and review["one_pass_only"] == []

    no_method_figure = check_figures(pdf)
    apply_review(no_method_figure, [parse_answers(_answer([1, 2], opening), [1, 2])], scope="all")
    review = no_method_figure["figures"][0]["review"]
    assert review["shown"] == [] and [(item["code"], item["level"]) for item in review["tips"]] == [("C1", "tip")]

    # With Figure 1 alone the model has not seen the rest of the paper, so nothing is said about the paper as a whole.
    only_first = check_figures(pdf)
    lonely = _answer([1], opening, P1={"status": "problem", "evidence": "No figure shows the method.", "fix": "Add one."})
    apply_review(only_first, [parse_answers(lonely, [1])], scope="first")
    assert only_first["figures"][0]["review"]["tips"] == [] and only_first["review"]["paper_level"] == []


def test_with_two_passes_only_what_both_report_is_shown(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}])
    result = check_figures(pdf)
    first = _answer([1], {1: {"C2": ("Panel (b) has no label.", "Label it."), "C4": ("The caption only names the plot.", "State the result.")}})
    second = _answer(
        [1],
        {1: {"C2": ("The right panel is unlabeled.", "Add a label."), "A3": ("The legend covers a curve.", "Move it."), "C6": ('The caption says 0.52, the bar says 0.25.', "Correct one of them.")}},
    )
    apply_review(result, [parse_answers(first, [1]), parse_answers(second, [1])], scope="all")

    review = result["figures"][0]["review"]
    assert [item["code"] for item in review["shown"]] == ["C6", "C2"]
    assert review["shown"][1]["evidence"] == "Panel (b) has no label." and review["shown"][1]["passes"] == 2  # the wording of the first pass
    # An error in the figure's text is shown even though only one pass caught it, and is marked as such.
    assert review["shown"][0]["passes"] == 1 and review["shown"][0]["evidence"].startswith("The caption says 0.52")
    assert "(one pass only)" in format_review_markdown(result)
    assert sorted(item["code"] for item in review["one_pass_only"]) == ["A3", "C4"]
    assert result["review"]["passes"] == 2 and result["model_calls"] == 2


@pytest.mark.parametrize(
    "status, expected",
    [
        ("problem", [("L3", "fix")]),  # color is the only cue and the measured colors look alike
        ("ok", []),  # another cue exists, so the measured tip is dropped as well
        ("unclear", [("confusable_colors", "tip")]),  # the model could not tell: the measured tip stays
    ],
)
def test_color_only_finding_uses_the_measured_colors(tmp_path: Path, status: str, expected: list[tuple[str, str]]) -> None:
    pdf = _paper(tmp_path, [{"colors": ("#ff7f0e", "#2ca02c")}])
    result = check_figures(pdf)
    assert result["figures"][0]["findings"] == [{"code": "confusable_colors", "level": "tip"}]
    answer = _answer([1])
    answer["figures"][0]["checks"]["L3"] = {"status": status, "evidence": "Both curves are solid lines without markers." if status == "problem" else "", "fix": ""}
    apply_review(result, [parse_answers(answer, [1])], scope="all")
    review = result["figures"][0]["review"]
    assert [(item["code"], item["level"]) for item in review["shown"] + review["tips"]] == expected


def test_the_model_is_asked_once_per_pass_and_cached_answers_are_reused(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}, {}])
    result = check_figures(pdf)
    model = _ScriptedVision([_answer([1, 2]), _answer([1, 2], {2: {"C4": ("The caption only names the plot.", "State the result.")}})])
    store = CheckpointStore(tmp_path / "cache.jsonl")

    request, answers = run_review(pdf, result, model, work_dir=tmp_path / "work", scope="all", passes=2, lang="zh", checkpoint=store)
    assert len(model.calls) == 2 and len(answers) == 2
    assert [entry["num"] for entry in request["figures"]] == [1, 2]
    call = model.calls[0]
    assert "Figure review checklist" in call["system"] and "Simplified Chinese" in call["system"]
    assert len(call["images"]) == 2 and all(path.is_file() and path.suffix == ".png" for path in call["images"])
    sent = json.loads(call["user"].split("\n", 1)[1])
    assert [figure["image_index"] for figure in sent["figures"]] == [1, 2]
    assert sent["figures"][0]["caption"].startswith("Figure 1:") and "lettering_pt" in sent["figures"][0]["measured"]
    assert "draft" not in call["user"]  # the file name of the candidate is not sent

    again = _ScriptedVision([_answer([1, 2])])
    _, cached = run_review(pdf, result, again, work_dir=tmp_path / "work", scope="all", passes=2, lang="zh", checkpoint=CheckpointStore(tmp_path / "cache.jsonl"))
    assert again.calls == [] and cached == answers

    with pytest.raises(RuntimeError, match="needs a model that reads images"):
        run_review(pdf, result, _TextOnly([_answer([1, 2])]), work_dir=tmp_path / "work", scope="all")


def test_a_malformed_answer_is_asked_for_once_more_and_then_gives_up(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{}])
    result = check_figures(pdf)
    broken = {"paper": "candidate", "figures": []}  # no entry for Figure 1

    recovers = _ScriptedVision([broken, _answer([1])])
    _, answers = run_review(pdf, result, recovers, work_dir=tmp_path / "work", scope="all", passes=1)
    assert len(recovers.calls) == 2 and len(answers) == 1

    never = _ScriptedVision([broken])
    with pytest.raises(ValueError, match="did not have the expected shape"):
        run_review(pdf, result, never, work_dir=tmp_path / "work", scope="all", passes=1)
    assert len(never.calls) == 2


def test_reports_show_the_review_next_to_the_measurements(tmp_path: Path) -> None:
    pdf = _paper(tmp_path, [{"text_size": 4.5}, {}])
    result = check_figures(pdf)
    answer = _answer(
        [1, 2],
        {1: {"C6": ('The legend says "basline".', "Correct the spelling.")}, 2: {"C8": ('"Router 2" and "router 2" are both used.', "Use one.")}},
        P2={"status": "problem", "figures": [1, 2], "evidence": "Both plot accuracy against cost.", "fix": "Show them as two panels."},
    )
    apply_review(result, [parse_answers(answer, [1, 2])], scope="all", model="mock:vision")

    report = format_review_markdown(result)
    assert "## What to change first" in report
    assert "1. **figures that could be merged (Figure 1, 2).** Both plot accuracy against cost. Show them as two panels." in report
    assert "| 1 | 1 | results plot | Router 1 is cheaper at equal accuracy. | ● Fix | ● Fix |  |  |" in report
    assert '- **Fix: error in figure text or caption.** The legend says "basline". How to fix: Correct the spelling.' in report
    assert "- **Fix: lettering too small.** 100% of the lettering is under 6 pt" in report
    assert "- Done well: Clear axes." in report
    assert "- **Tip: small typographic slip.**" in report
    assert "Contrast is reported only when it is under 3:1." in report
    assert "最值得先改的几件事" in format_review_markdown(result, lang="zh")

    page = build_figures_html(result, pdf, lang="zh")
    assert page.count("data:image/jpeg;base64,") == 2  # one picture per figure, inside the page itself
    assert "图内文字或图注有错" in page and "模型判断" in page and "实测" in page
    assert "<details><summary>提示（1 条）</summary>" in page  # tips are folded away under the findings
    # A figure whose lettering cannot be read is marked as not measured instead of looking clean.
    assert _category_cells({"lettering": None, "findings": []}, "en")[0] == "?"
    assert "<script" not in page and "http://" not in page and "https://" not in page


def test_command_line_review_through_the_host_subagent_route(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = _paper(tmp_path, [{}, {}])
    out, cache = tmp_path / "out" / "check.md", tmp_path / "cache.jsonl"
    command = ["figures", "--candidate", str(pdf), "--review", "all", "--passes", "1", "--model", "host", "--html", "--out", str(out), "--checkpoint", str(cache)]
    assert build_parser().parse_args(["figures", "--candidate", str(pdf)]).review is None  # off unless asked for
    assert build_parser().parse_args(["figures", "--candidate", str(pdf), "--review"]).passes == 2

    assert main(["figures", "--candidate", str(pdf), "--out", str(out)]) == 0  # without --review no model is involved
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["model_calls"] == 0
    assert "0 model calls" in capsys.readouterr().out

    assert main(command) == 3  # the answers are missing: tasks are exported for the host agent
    tasks_path = out.parent / ".p_accept_subagent" / "tasks.json"
    bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
    assert bundle["stage"] == "figure_review" and len(bundle["tasks"]) == 1
    task = bundle["tasks"][0]
    assert len(task["image_paths"]) == 2 and task["record_template"]["figures"] == [1, 2]

    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps({task["cache_key"]: {"paper": "candidate", "figures": []}}), encoding="utf-8")
    with pytest.raises(Exception):  # an answer without the figures is refused, and nothing is stored
        main(["submit-subagent-results", "--tasks", str(tasks_path), "--responses", str(responses), "--checkpoint", str(cache)])
    answer = _answer([1, 2], {2: {"C4": ("The caption only names the plot.", "State the result.")}})
    responses.write_text(json.dumps({task["cache_key"]: answer}), encoding="utf-8")
    assert main(["submit-subagent-results", "--tasks", str(tasks_path), "--responses", str(responses), "--checkpoint", str(cache)]) == 0

    capsys.readouterr()
    assert main(command) == 0
    assert "measured + model review, 1 model calls" in capsys.readouterr().out
    saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["review"]["figures"] == [1, 2] and saved["figures"][1]["review"]["shown"][0]["code"] == "C4"
    assert "caption states no takeaway" in out.read_text(encoding="utf-8")
    assert out.with_suffix(".html").read_text(encoding="utf-8").startswith("<!doctype html>")
