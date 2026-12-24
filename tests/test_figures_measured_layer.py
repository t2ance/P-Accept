"""`p-accept figures`, measured layer: find figures from their captions and measure what the PDF records.

Every PDF is built inside the test, so the expected sizes, resolutions and positions are known exactly.
No model is called anywhere on this path.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
import pymupdf
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p_accept.cli import main
from p_accept.figures import check_figures, confusable_pairs, contrast_ratio, delta_e_2000, format_figures_markdown

PARAGRAPH = "The router sends each patch token to one of three paths according to a learned score. " * 4


def _new_page(doc: pymupdf.Document) -> pymupdf.Page:
    return doc.new_page(width=612, height=792)


def _paragraph(page: pymupdf.Page, top: float, *, size: float = 10) -> None:
    page.insert_textbox(pymupdf.Rect(72, top, 540, top + 90), PARAGRAPH, fontsize=size)


def _plot_box(page: pymupdf.Page, rect: pymupdf.Rect) -> None:
    """A drawn frame with a curve inside, standing in for a vector plot."""
    page.draw_rect(rect, color=(0, 0, 0), width=1)
    page.draw_line((rect.x0 + 10, rect.y1 - 10), (rect.x1 - 10, rect.y0 + 10), color=(0.1, 0.3, 0.6), width=1.5)


def _by_number(result: dict) -> dict[int, dict]:
    return {figure["number"]: figure for figure in result["figures"]}


def _rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _unit(value: str) -> tuple[float, float, float]:
    red, green, blue = _rgb(value)
    return red / 255, green / 255, blue / 255


def test_lettering_is_measured_at_print_size_and_small_lettering_is_reported(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    _plot_box(page, pymupdf.Rect(100, 200, 500, 380))
    page.insert_text((120, 230), "accuracy", fontsize=8)  # 8 characters at 8 pt
    page.insert_text((120, 370), "tick-labels-are-small", fontsize=4.5)  # 21 characters at 4.5 pt
    page.insert_text((100, 400), "Figure 1: Accuracy against cost for three routers.", fontsize=9)
    _paragraph(page, 430)
    page = _new_page(doc)
    _plot_box(page, pymupdf.Rect(100, 100, 500, 280))
    page.insert_text((120, 130), "throughput", fontsize=9)
    page.insert_text((100, 300), "Figure 2: Throughput against cost.", fontsize=9)
    _paragraph(page, 330)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    figures = _by_number(result)
    assert sorted(figures) == [1, 2]
    assert (figures[1]["page"], figures[2]["page"]) == (1, 2)
    assert result["captions_not_located"] == []
    assert result["model_calls"] == 0 and result["part_of_p_accept"] is False

    first = figures[1]
    assert first["lettering"]["characters"] == 29
    assert first["lettering"]["smallest_pt"] == 4.5
    assert first["lettering"]["median_pt"] == 4.5
    assert first["lettering"]["share_below_6pt"] == pytest.approx(21 / 29, abs=0.01)
    assert first["findings"] == [{"code": "small_text", "level": "fix"}]
    assert 162 < first["bbox"][1] < 200  # the paragraph above the figure stays outside its box
    assert first["bbox"][0] < 100 and first["bbox"][2] > 500  # a short caption at the left does not narrow the box
    assert first["bbox"][3] == pytest.approx(391, abs=3)  # the box ends where the caption starts

    assert figures[2]["lettering"]["smallest_pt"] == 9.0
    assert figures[2]["findings"] == []
    assert result["summary"] == {
        "figures": 2,
        "small_text": 1,
        "low_contrast_text": 0,
        "low_resolution_image": 0,
        "confusable_colors": 0,
        "type3_font": 0,
    }

    report = format_figures_markdown(result)
    assert "No model was called, and nothing here is part of P(Accept)." in report
    assert "| 1 | 1 | 4.5 pt / 4.5 pt | 72% |" in report
    assert "**Fix: lettering too small.** 72% of the lettering is under 6 pt" in report
    assert "## Figure 2" not in report  # a figure without findings appears in the table only
    assert "图内 72% 的文字小于 6 pt" in format_figures_markdown(result, lang="zh")


def test_lettering_between_5_and_6_pt_is_advice_and_under_5_pt_is_a_fix(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for number, size in ((1, 5.5), (2, 4.5)):  # Nature accepts 5 to 7 pt; no guideline accepts less than 5 pt
        page = _new_page(doc)
        _plot_box(page, pymupdf.Rect(100, 200, 500, 380))
        page.insert_text((120, 230), "tick-labels-and-legend", fontsize=size)
        page.insert_text((100, 400), f"Figure {number}: Accuracy against cost.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    figures = _by_number(result)
    assert figures[1]["lettering"]["share_below_6pt"] == 1.0 and figures[1]["lettering"]["share_below_5pt"] == 0.0
    assert figures[1]["findings"] == [{"code": "small_text", "level": "advice"}]
    assert figures[2]["findings"] == [{"code": "small_text", "level": "fix"}]
    report = format_figures_markdown(result)
    assert "**Consider: lettering too small.** 100% of the lettering is under 6 pt at print size, 0% under 5 pt" in report
    assert "**Fix: lettering too small.** 100% of the lettering is under 6 pt at print size, 100% under 5 pt" in report


def test_leftover_invisible_text_is_not_counted_as_lettering(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    _plot_box(page, pymupdf.Rect(100, 200, 500, 380))
    page.insert_text((120, 230), "accuracy", fontsize=8)
    page.insert_text((300, 300), "hidden-export-leftover", fontsize=0.5)
    page.insert_text((100, 400), "Figure 1: Accuracy against cost.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    lettering = check_figures(tmp_path / "draft.pdf")["figures"][0]["lettering"]
    assert lettering["characters"] == 8
    assert lettering["smallest_pt"] == 8.0
    assert lettering["share_below_6pt"] == 0.0


def test_image_resolution_is_read_at_print_size(tmp_path: Path) -> None:
    def _image(width: int, height: int) -> pymupdf.Pixmap:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
        pix.clear_with(180)
        return pix

    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    page.insert_image(pymupdf.Rect(100, 200, 400, 400), pixmap=_image(60, 40))  # 300 pt wide: 60 / (300 / 72) = 14 dpi
    page.insert_text((100, 420), "Figure 1: A screenshot exported too small.", fontsize=9)
    page = _new_page(doc)
    page.insert_image(pymupdf.Rect(100, 100, 400, 300), pixmap=_image(1500, 1000))  # 360 dpi
    page.insert_text((100, 320), "Figure 2: The same panel at full resolution.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figures = _by_number(check_figures(tmp_path / "draft.pdf"))
    assert figures[1]["images"][0]["pixels"] == [60, 40]
    assert figures[1]["images"][0]["dpi"] == 14
    assert figures[1]["lettering"] is None  # nothing readable inside an image
    assert figures[1]["findings"] == [{"code": "low_resolution_image", "level": "advice", "dpi": 14}]
    assert figures[2]["images"][0]["dpi"] == 360
    assert figures[2]["findings"] == []


def test_two_figures_side_by_side_get_separate_boxes(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    _plot_box(page, pymupdf.Rect(80, 200, 290, 360))
    page.insert_text((100, 230), "left-panel", fontsize=4)
    page.insert_text((80, 380), "Figure 1: Loss on the left.", fontsize=9)
    _plot_box(page, pymupdf.Rect(322, 200, 532, 360))
    page.insert_text((342, 230), "right-panel", fontsize=9)
    page.insert_text((322, 380), "Figure 2: Accuracy on the right.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figures = _by_number(check_figures(tmp_path / "draft.pdf"))
    assert figures[1]["bbox"][2] < figures[2]["bbox"][0]
    assert figures[1]["lettering"]["smallest_pt"] == 4.0
    assert figures[2]["lettering"]["smallest_pt"] == 9.0


def test_figure_whose_blank_margin_runs_under_the_caption_is_still_found(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    page.draw_rect(pymupdf.Rect(100, 200, 500, 404), color=(1, 1, 1), fill=(1, 1, 1))  # white canvas of the plot
    _plot_box(page, pymupdf.Rect(120, 210, 480, 380))
    page.insert_text((140, 240), "accuracy", fontsize=8)
    page.insert_text((100, 400), "Figure 1: Accuracy against cost, set tight under the plot.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    assert result["captions_not_located"] == []
    figure = result["figures"][0]
    assert figure["bbox"][3] == pytest.approx(391, abs=3)  # the box still ends where the caption starts
    assert figure["lettering"]["characters"] == 8


def test_two_column_page_keeps_each_figure_in_its_own_column(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    page.draw_line((54, 60), (558, 60), color=(0, 0, 0), width=1)  # header rule right above both figures
    _plot_box(page, pymupdf.Rect(54, 64, 290, 200))
    page.insert_text((70, 90), "left-figure", fontsize=4)
    page.insert_text((54, 215), "Figure 1: Loss in the left column.", fontsize=9)
    _plot_box(page, pymupdf.Rect(322, 64, 558, 260))
    page.insert_text((340, 90), "right-figure", fontsize=9)
    page.insert_text((322, 275), "Figure 2: Accuracy in the right column.", fontsize=9)
    for top in (240, 420, 600):
        page.insert_textbox(pymupdf.Rect(54, top, 290, top + 170), PARAGRAPH, fontsize=10)
    for top in (300, 480):
        page.insert_textbox(pymupdf.Rect(322, top, 558, top + 170), PARAGRAPH, fontsize=10)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figures = _by_number(check_figures(tmp_path / "draft.pdf"))
    assert sorted(figures) == [1, 2]
    assert figures[1]["bbox"][2] < 300 <= figures[2]["bbox"][0]  # each box stays on its side of the column gap
    assert figures[1]["lettering"]["smallest_pt"] == 4.0
    assert figures[2]["lettering"]["smallest_pt"] == 9.0


def test_marks_hidden_by_the_axes_do_not_enlarge_the_figure(tmp_path: Path) -> None:
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar([0, 1, 2], [0.5, 400.0, 0.7])  # the middle bar is 400 times taller than the axes
        ax.set_ylim(0, 1)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf")
        plt.close(fig)
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    page.show_pdf_page(pymupdf.Rect(100, 300, 400, 450), pymupdf.open(stream=buffer.getvalue(), filetype="pdf"), 0)
    page.insert_text((100, 470), "Figure 1: One bar runs far beyond the axes and is cut off there.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    assert result["captions_not_located"] == []
    assert result["figures"][0]["bbox"][1] == pytest.approx(295, abs=3)  # the top of the plot as placed, not of the bar


def test_running_header_is_not_part_of_a_figure_at_the_top_of_a_page(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for number in range(3):
        page = _new_page(doc)
        page.insert_text((108, 36), "Published as a conference paper at ICLR 2027", fontsize=8)
        if number == 0:
            _plot_box(page, pymupdf.Rect(108, 44, 504, 200))
            page.insert_text((130, 80), "accuracy", fontsize=7)
            page.insert_text((108, 220), "Figure 1: A figure set right under the running header.", fontsize=9)
        _paragraph(page, 260)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figure = check_figures(tmp_path / "draft.pdf")["figures"][0]
    assert figure["lettering"]["characters"] == 8  # "accuracy" only, without the header line
    assert figure["bbox"][1] == pytest.approx(39, abs=2)


def test_table_rule_just_above_a_figure_does_not_pull_table_rows_into_it(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    # The last two rows of a table and its bottom rule, which TeX sets as a thin filled bar.
    page.insert_text((110, 180), "Model-A 120 0.271 0.183", fontsize=7.8)
    page.insert_text((110, 190), "Model-B 60 0.344 0.149", fontsize=7.8)
    page.draw_rect(pymupdf.Rect(108, 194, 504, 194.8), color=None, fill=(0, 0, 0))
    _plot_box(page, pymupdf.Rect(110, 200, 500, 380))
    page.insert_text((130, 230), "accuracy", fontsize=9)
    page.insert_text((108, 400), "Figure 1: Accuracy against cost.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figure = check_figures(tmp_path / "draft.pdf")["figures"][0]
    assert figure["bbox"][1] > 194.8  # the box starts below the rule
    assert figure["lettering"]["characters"] == 8  # "accuracy" only: the table rows are not figure lettering
    assert figure["lettering"]["median_pt"] == 9.0


def test_sentence_starting_with_a_figure_number_does_not_hide_the_real_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    page.insert_text((72, 200), "Figure 1. shows that the curve flattens after epoch 40.", fontsize=10)  # running text
    _paragraph(page, 230)
    page.insert_text((72, 700), "Figure 7: A caption whose figure failed to compile.", fontsize=9)
    page = _new_page(doc)
    _plot_box(page, pymupdf.Rect(100, 100, 500, 280))
    page.insert_text((100, 300), "Figure 1: Validation loss by epoch.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    assert [(figure["number"], figure["page"]) for figure in result["figures"]] == [(1, 2)]
    assert result["captions_not_located"] == [7]
    assert "Not measured: figure 7." in format_figures_markdown(result)


def test_long_small_text_inside_a_figure_belongs_to_the_figure(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    box = pymupdf.Rect(100, 200, 500, 380)
    page.draw_rect(box, color=(0, 0, 0), fill=(0.93, 0.95, 0.98), width=1)
    page.draw_rect(pymupdf.Rect(110, 320, 490, 370), color=(0, 0, 0), width=1)
    page.insert_textbox(pymupdf.Rect(110, 210, 490, 310), PARAGRAPH, fontsize=5)  # a text box of the diagram
    page.insert_text((100, 400), "Figure 1: Overview of the pipeline.", fontsize=9)
    _paragraph(page, 430)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figure = check_figures(tmp_path / "draft.pdf")["figures"][0]
    assert figure["bbox"][1] == pytest.approx(195, abs=2)  # the text box did not cut the figure in two
    assert figure["lettering"]["characters"] >= 180
    assert figure["lettering"]["median_pt"] == 5.0


def _matplotlib_page(fonttype: int) -> pymupdf.Document:
    """A 6 x 3 inch matplotlib plot with 10 pt lettering, saved as a one-page PDF."""
    with plt.rc_context({"pdf.fonttype": fonttype, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot([0, 1, 2], [0.2, 0.6, 0.7])
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf")
        plt.close(fig)
    return pymupdf.open(stream=buffer.getvalue(), filetype="pdf")


@pytest.mark.parametrize("fonttype, expect_tip", [(3, True), (42, False)])
def test_embedded_plot_is_measured_after_scaling_and_type3_fonts_are_reported(
    tmp_path: Path, fonttype: int, expect_tip: bool
) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _paragraph(page, 72)
    plot = _matplotlib_page(fonttype)
    page.show_pdf_page(pymupdf.Rect(100, 200, 400, 350), plot, 0)  # 432 pt wide plot shown 300 pt wide
    page.insert_text((100, 370), "Figure 1: Accuracy by epoch.", fontsize=9)
    _paragraph(page, 400)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    figure = check_figures(tmp_path / "draft.pdf")["figures"][0]
    assert figure["lettering"]["median_pt"] == pytest.approx(10 * 300 / 432, abs=0.15)  # 6.9 pt in print
    assert figure["lettering"]["share_below_6pt"] == 0.0
    assert (figure["lettering"]["type3_share"] == 1.0) is expect_tip
    assert ({"code": "type3_font", "level": "tip"} in figure["findings"]) is expect_tip


def test_cli_writes_markdown_and_json_and_rejects_other_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _plot_box(page, pymupdf.Rect(100, 200, 500, 380))
    page.insert_text((120, 230), "tiny-axis-labels", fontsize=4)
    page.insert_text((100, 400), "Figure 1: Accuracy against cost.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    assert main(["figures", "--candidate", str(tmp_path / "draft.pdf"), "--out", str(tmp_path / "out" / "check.md"), "--lang", "zh"]) == 0
    assert "0 model calls" in capsys.readouterr().out
    report = (tmp_path / "out" / "check.md").read_text(encoding="utf-8")
    assert report.startswith("# 图表检查: draft.pdf")
    assert "不计入录用概率" in report
    saved = json.loads((tmp_path / "out" / "check.json").read_text(encoding="utf-8"))
    assert saved["summary"]["small_text"] == 1 and saved["model_calls"] == 0

    # A dot in the output name is kept: only a trailing .md or .json counts as the extension.
    assert main(["figures", "--candidate", str(tmp_path / "draft.pdf"), "--out", str(tmp_path / "draft.v2")]) == 0
    assert (tmp_path / "draft.v2.md").exists() and (tmp_path / "draft.v2.json").exists()

    (tmp_path / "draft.md").write_text("# A draft without figures\n", encoding="utf-8")
    assert main(["figures", "--candidate", str(tmp_path / "draft.md")]) == 1
    assert main(["figures", "--candidate", str(tmp_path / "missing.pdf")]) == 1


def test_pdf_without_figures_gives_an_empty_report(tmp_path: Path) -> None:
    doc = pymupdf.open()
    _paragraph(_new_page(doc), 72)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    assert result["figures"] == [] and result["summary"]["figures"] == 0
    assert "No numbered figure was found in this PDF." in format_figures_markdown(result)



def test_color_math_matches_published_reference_values() -> None:
    # CIEDE2000: test data published with Sharma, Wu and Dalal (2005).
    for lab_a, lab_b, expected in [
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
        ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
        ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
        ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ]:
        assert delta_e_2000(lab_a, lab_b) == pytest.approx(expected, abs=1e-4)
        assert delta_e_2000(lab_b, lab_a) == pytest.approx(expected, abs=1e-4)
    # WCAG 2.1 contrast: black on white is 21:1, and #767676 is the lightest grey that reaches 4.5:1 on white.
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert contrast_ratio(_rgb("#767676"), (255, 255, 255)) == pytest.approx(4.54, abs=0.01)
    assert contrast_ratio(_rgb("#777777"), (255, 255, 255)) < 4.5
    assert contrast_ratio(_rgb("#949494"), (255, 255, 255)) == pytest.approx(3.03, abs=0.01)


def test_palettes_made_for_color_blind_readers_pass_and_red_green_pairs_are_reported() -> None:
    okabe_ito = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
    tol_bright = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]
    assert confusable_pairs([_rgb(color) for color in okabe_ito]) == []
    assert confusable_pairs([_rgb(color) for color in tol_bright]) == []

    tab10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    reported = {tuple(pair["colors"]) for pair in confusable_pairs([_rgb(color) for color in tab10])}
    assert ("#ff7f0e", "#2ca02c") in reported  # matplotlib's default orange and green
    assert ("#2ca02c", "#d62728") in reported  # and its green and red
    assert ("#1f77b4", "#ff7f0e") not in reported  # blue and orange stay apart

    [pair] = confusable_pairs([_rgb("#ff0000"), _rgb("#008000")])
    assert pair["delta_e"] > 5 * pair["delta_e_red_green"] and pair["delta_e_red_green"] < 9


def test_low_contrast_lettering_is_reported_with_its_colors(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = _new_page(doc)
    _plot_box(page, pymupdf.Rect(100, 200, 500, 380))
    page.draw_rect(pymupdf.Rect(300, 220, 480, 260), color=None, fill=(0.1, 0.1, 0.35))  # a dark label box
    page.insert_text((310, 245), "white-on-dark-label", fontsize=9, color=(1, 1, 1))  # 19 characters, strong contrast
    page.insert_text((120, 230), "axis-title-in-black", fontsize=9)  # 19 characters, strong contrast
    page.insert_text((120, 300), "pale-grey-note", fontsize=9, color=(0.75, 0.75, 0.75))  # 14 characters, 1.8:1
    page.insert_text((120, 340), "hidden", fontsize=9, color=(1, 1, 1))  # white on white cannot be seen at all
    page.insert_text((100, 400), "Figure 1: Accuracy against cost.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    figure = result["figures"][0]
    assert figure["contrast"] == {
        "characters": 52,
        "characters_below_3": 14,
        "share_below_3": 0.27,
        "lowest_ratio": 1.8,
        "lowest_pair": ["#bfbfbf", "#ffffff"],
    }
    assert figure["findings"] == [{"code": "low_contrast_text", "level": "advice"}]
    assert result["summary"]["low_contrast_text"] == 1
    report = format_figures_markdown(result)
    assert "**Consider: low-contrast lettering.** 27% of the lettering has a contrast under 3:1" in report
    assert "(lowest 1.8:1, #bfbfbf on #ffffff)" in report
    assert "最低 1.8:1，#bfbfbf 的字在 #ffffff 的底上" in format_figures_markdown(result, lang="zh")


def test_series_colors_that_look_alike_are_a_tip_and_a_safe_palette_is_not_reported(tmp_path: Path) -> None:
    doc = pymupdf.open()
    palettes = {
        1: ["#1f77b4", "#ff7f0e", "#2ca02c"],  # the first three default colors of matplotlib
        2: ["#0072b2", "#e69f00", "#cc79a7"],  # three Okabe-Ito colors
        3: [f"#{16 * step + 8:02x}{255 - 16 * step:02x}{(64 * step) % 256:02x}" for step in range(14)],  # a color map
    }
    for number, colors in palettes.items():
        page = _new_page(doc)
        page.draw_rect(pymupdf.Rect(100, 200, 500, 380), color=(0, 0, 0), width=1)
        for row, color in enumerate(colors):
            page.draw_line((110, 215 + 8 * row), (490, 225 + 8 * row), color=_unit(color), width=1.5)
        # Pale red and green tints behind the plot are backgrounds, not series.
        page.draw_rect(pymupdf.Rect(110, 345, 200, 372), color=None, fill=_unit("#f8cecc"))
        page.draw_rect(pymupdf.Rect(210, 345, 300, 372), color=None, fill=_unit("#d5e8d4"))
        page.insert_text((100, 400), f"Figure {number}: Curves in {len(colors)} colors.", fontsize=9)
    doc.save(tmp_path / "draft.pdf")
    doc.close()

    result = check_figures(tmp_path / "draft.pdf")
    figures = _by_number(result)
    assert set(figures[1]["colors"]["palette"]) == set(palettes[1])
    [pair] = figures[1]["colors"]["confusable_pairs"]
    assert pair["colors"] == ["#ff7f0e", "#2ca02c"]
    assert figures[1]["findings"] == [{"code": "confusable_colors", "level": "tip"}]

    assert set(figures[2]["colors"]["palette"]) == set(palettes[2])
    assert figures[2]["colors"]["confusable_pairs"] == [] and figures[2]["findings"] == []

    assert figures[3]["colors"] is None and figures[3]["findings"] == []  # too many colors for a set of series
    assert result["summary"]["confusable_colors"] == 1
    assert "**Tip: colors that look alike.** #ff7f0e and #2ca02c look alike with red-green color blindness." in format_figures_markdown(result)
    assert "#ff7f0e 和 #2ca02c 在红绿色盲读者眼中很接近" in format_figures_markdown(result, lang="zh")
