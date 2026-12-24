"""Reports of the figure check: Markdown, and a self-contained HTML page that shows every figure next to its findings.

Both work with or without the model-assisted review. Nothing here calls a model.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import pymupdf

from p_accept.figure_review import CHECKS, MEASURED, figure_clip
from p_accept.figures import _TEXT, describe_finding

CATEGORIES = ("legibility", "content", "consistency", "layout")
IMAGE_DPI = 130
IMAGE_MAX_WIDTH = 1100  # pixels

TEXT: dict[str, dict[str, Any]] = {
    "en": {
        "title": "Figure check",
        "measured_only": "Measured from the PDF file. No model was called, and nothing here is part of P(Accept).",
        "with_review": "Lettering, contrast, resolution, colors and fonts are measured from the PDF file. Figures {figures} were also read by a model ({model}, {passes}), which answered a fixed checklist; fixed rules then kept at most five findings per figure. Nothing here is part of P(Accept).",
        "one_pass": "one pass",
        "two_passes": "{n} independent passes; a model finding is shown only if every pass reported it",
        "first": "What to change first",
        "nothing_first": "Nothing stands out across the figures.",
        "in_figures": "Figure {numbers}",
        "inventory": "All figures",
        "columns": ["Figure", "Page", "Kind", "What it shows"],
        "categories": {"legibility": "Legibility", "content": "Content and caption", "consistency": "Consistency", "layout": "Layout"},
        "roles": {"result_plot": "results plot", "qualitative": "qualitative examples", "overview": "method overview", "illustration": "illustration", "table_like": "table as a figure"},
        "not_reviewed": "not read by the model",
        "figure": "Figure {number}",
        "page": "page {page}",
        "lettering": "Lettering: median {median} pt, smallest {smallest} pt",
        "no_lettering": "Lettering: not readable (image or outlined text), so its size and contrast were not checked",
        "not_measured": "not measured",
        "appendix": "appendix",
        "appendix_figures": "in the appendix: Figure {numbers}",
        "tips": "Tips ({n})",
        "once": "one pass only",
        "contrast_note": "Contrast is reported only when it is under 3:1. WCAG asks for 4.5:1 for ordinary text and 3:1 for large text.",
        "contrast": "lowest contrast {ratio}:1",
        "image": "largest image {dpi} dpi",
        "how": "How to fix",
        "measured": "measured",
        "model": "model",
        "good": "Done well",
        "clean": "Nothing was found.",
        "left_out": "Ranked lower and not listed above ({n})",
        "one_pass_only": "Reported by one pass only ({n})",
        "missed": "Not measured: figure {numbers}. The caption was found, but no drawing or image sits directly above it.",
        "none": "No numbered figure was found in this PDF.",
        "names": {
            "C1": "first figure is a results plot", "C2": "not understandable from figure and caption alone", "C3": "overview is incomplete",
            "C4": "caption states no takeaway", "C5": "a visual encoding is not explained", "C6": "error in figure text or caption",
            "C7": "axes or numbers are poorly expressed", "C8": "small typographic slip", "L3": "told apart by color only",
            "S1": "the same thing is drawn differently", "S4": "departs from common plotting conventions", "A1": "own method is not marked",
            "A2": "extra colors are not explained", "A3": "a legend or label hides content", "A4": "whole sentences inside nodes",
            "A5": "too many small panels", "A6": "panels are not uniform", "A7": "legend or axis title repeated",
            "A8": "too much blank space", "A9": "reading order is unclear", "A10": "too many or too vivid colors",
            "P1": "a figure seems to be missing", "P2": "figures that could be merged",
        },  # fmt: skip
    },
    "zh": {
        "title": "图表检查",
        "measured_only": "全部由 PDF 文件实测得出，没有调用模型，也不计入录用概率。",
        "with_review": "文字大小、对比度、分辨率、颜色和字体由 PDF 文件实测得出。图 {figures} 另外由模型（{model}，{passes}）按固定清单看图作答，再由固定规则选出每张图最多五条。以上都不计入录用概率。",
        "one_pass": "看一遍",
        "two_passes": "独立看 {n} 遍，每一遍都报出的才显示",
        "first": "最值得先改的几件事",
        "nothing_first": "各张图之间没有突出的共同问题。",
        "in_figures": "图 {numbers}",
        "inventory": "全部图",
        "columns": ["图", "页", "类型", "这张图讲什么"],
        "categories": {"legibility": "可读性", "content": "内容与图注", "consistency": "一致性与风格", "layout": "版面与审美"},
        "roles": {"result_plot": "结果图", "qualitative": "定性示例图", "overview": "方法概览图", "illustration": "示意图", "table_like": "表格型图"},
        "not_reviewed": "模型未看",
        "figure": "图 {number}",
        "page": "第 {page} 页",
        "lettering": "图内文字：中位 {median} pt，最小 {smallest} pt",
        "no_lettering": "图内文字：读不出（位图或已转轮廓），字号和对比度没有检查",
        "not_measured": "未量测",
        "appendix": "附录",
        "appendix_figures": "附录：图 {numbers}",
        "tips": "提示（{n} 条）",
        "once": "只有一遍报出",
        "contrast_note": "对比度低于 3:1 才会报告。WCAG 对普通文字的要求是 4.5:1，对大号文字是 3:1。",
        "contrast": "最低对比度 {ratio}:1",
        "image": "最大的位图 {dpi} dpi",
        "how": "怎么改",
        "measured": "实测",
        "model": "模型判断",
        "good": "做得好",
        "clean": "没有检查出问题。",
        "left_out": "排在后面、上面没有列出的（{n} 条）",
        "one_pass_only": "只有一遍报出（{n} 条）",
        "missed": "未量测：图 {numbers}。找到了图注，但图注正上方没有图形或位图。",
        "none": "这份 PDF 里没有找到带编号的图。",
        "names": {
            "C1": "首图是统计图，看不出方法", "C2": "只看图和图注看不懂", "C3": "概览图不完整",
            "C4": "图注没有给出结论", "C5": "有视觉编码没有解释", "C6": "图内文字或图注有错",
            "C7": "坐标或数值表达不当", "C8": "文字排版小瑕疵", "L3": "只靠颜色区分",
            "S1": "同一对象前后表示不一致", "S4": "偏离常见作图惯例", "A1": "看不出哪个是自己的方法",
            "A2": "多出来的颜色没有说明", "A3": "图例或标注遮挡内容", "A4": "节点里写了整句话",
            "A5": "面板太多太小", "A6": "面板大小或布局不统一", "A7": "图例或坐标标题重复出现",
            "A8": "留白过多", "A9": "读图顺序不清楚", "A10": "颜色过多或过艳",
            "P1": "可能缺一张图", "P2": "有几张图可以合并",
        },  # fmt: skip
    },
}
ICONS = {"fix": "●", "advice": "◐", "tip": "○"}


def _lang(lang: str) -> str:
    return "zh" if lang == "zh" else "en"


def _name(code: str, lang: str) -> str:
    return TEXT[lang]["names"].get(code) or _TEXT[lang]["names"][code]


def figure_items(figure: dict[str, Any], lang: str, part: str = "shown", passes: int = 1) -> list[dict[str, Any]]:
    """One list of a figure's findings in words: `shown`, `tips`, `left_out` or `one_pass_only`, in order.

    Without a review every measured finding is `shown` and the other lists are empty.
    """
    review = figure.get("review")
    if review:
        chosen = review[part]
    else:
        chosen = [{"code": f["code"], "level": f["level"], "source": "measured", "finding": f} for f in figure["findings"]] if part == "shown" else []
    items = []
    for item in chosen:
        if item["source"] == "measured":
            _, name, detail = describe_finding(figure, item["finding"], lang=lang)
            items.append({"level": item["level"], "name": name, "detail": detail, "fix": "", "source": "measured", "category": MEASURED[item["code"]], "one_pass": False})
        else:
            one_pass = part != "one_pass_only" and item.get("passes", passes) < passes
            items.append({"level": item["level"], "name": _name(item["code"], lang), "detail": item["evidence"], "fix": item["fix"], "source": "model", "category": CHECKS[item["code"]][0], "one_pass": one_pass})
    return items


def _category_cells(figure: dict[str, Any], lang: str) -> list[str | None]:
    """Per category, the most serious level among what the figure shows and its tips; "?" where nothing could be measured."""
    items = figure_items(figure, lang) + figure_items(figure, lang, "tips")
    cells: list[str | None] = []
    for category in CATEGORIES:
        found = [item["level"] for item in items if item["category"] == category]
        worst = next((level for level in ("fix", "advice", "tip") if level in found), None)
        cells.append("?" if worst is None and category == "legibility" and not figure.get("lettering") else worst)
    return cells


def _scope_line(result: dict[str, Any], lang: str) -> str:
    text = TEXT[lang]
    review = result.get("review")
    if not review:
        return text["measured_only"]
    passes = text["one_pass"] if review["passes"] == 1 else text["two_passes"].format(n=review["passes"])
    return text["with_review"].format(figures=", ".join(str(n) for n in review["figures"]), model=review["model"] or "model", passes=passes)


def _first_things(result: dict[str, Any], lang: str) -> list[tuple[str, str, str]]:
    """(level, headline, detail) of the paper-level findings and of the findings that recur across figures."""
    text, review = TEXT[lang], result.get("review") or {}
    out = []
    for item in review.get("paper_level", []):
        where = f" ({text['in_figures'].format(numbers=', '.join(str(n) for n in item['figures']))})" if item.get("figures") else ""
        out.append(("advice", _name(item["code"], lang) + where, " ".join(part for part in (item["evidence"], item["fix"]) if part)))
    appendix = set(review.get("appendix", []))
    for item in review.get("top", []):
        main = [str(n) for n in item["figures"] if n not in appendix]
        later = [str(n) for n in item["figures"] if n in appendix]
        places = [text["in_figures"].format(numbers=", ".join(main))] if main else []
        if later:
            places.append(text["appendix_figures"].format(numbers=", ".join(later)))
        out.append((item["level"], _name(item["code"], lang), "; ".join(places)))
    return out


def format_review_markdown(result: dict[str, Any], *, lang: str = "en") -> str:
    """Markdown report of the figure check, including the model-assisted review when `result` has one."""
    lang = _lang(lang)
    text, levels = TEXT[lang], _TEXT[lang]["levels"]
    lines = [f"# {text['title']}: {result['candidate']}", "", _scope_line(result, lang), ""]
    if not result["figures"]:
        return "\n".join([*lines, text["none"], ""])
    first = _first_things(result, lang)
    if result.get("review"):
        lines += [f"## {text['first']}", ""]
        lines += [f"{n}. **{headline}.** {detail}" for n, (_, headline, detail) in enumerate(first, 1)] or [text["nothing_first"]]
        lines.append("")
    lines += [f"## {text['inventory']}", "", "| " + " | ".join(text["columns"] + [text["categories"][c] for c in CATEGORIES]) + " |", "|---|---:|---|---|" + "---|" * len(CATEGORIES)]
    passes = (result.get("review") or {}).get("passes", 1)
    appendix = set((result.get("review") or {}).get("appendix", []))
    for figure in result["figures"]:
        review = figure.get("review")
        cells = [text["not_measured"] if level == "?" else (f"{ICONS[level]} {levels[level]}" if level else "") for level in _category_cells(figure, lang)]
        role = text["roles"][review["role"]] if review else text["not_reviewed"]
        page = f"{figure['page']} ({text['appendix']})" if figure["number"] in appendix else str(figure["page"])
        lines.append(f"| {figure['number']} | {page} | {role} | {review['one_line'] if review else ''} | " + " | ".join(cells) + " |")
    for figure in result["figures"]:
        review = figure.get("review")
        shown, tips, rest = (figure_items(figure, lang, part, passes) for part in ("shown", "tips", "left_out"))
        if not shown and not tips and not (review and review["strength"]):
            continue
        lines += ["", f"## {text['figure'].format(number=figure['number'])} ({text['page'].format(page=figure['page'])})", ""]
        for item in shown + tips:
            fix = f" {text['how']}: {item['fix']}" if item["fix"] else ""
            once = f" ({text['once']})" if item["one_pass"] else ""
            lines.append(f"- **{levels[item['level']]}: {item['name']}{once}.** {item['detail']}{fix}")
        if review and review["strength"]:
            lines.append(f"- {text['good']}: {review['strength']}")
        if rest:
            lines.append(f"- {text['left_out'].format(n=len(rest))}: " + "; ".join(item["name"] for item in rest))
    if result["captions_not_located"]:
        lines += ["", text["missed"].format(numbers=", ".join(str(n) for n in result["captions_not_located"]))]
    return "\n".join([*lines, "", _TEXT[lang]["notes"], text["contrast_note"], ""])


_CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#1c1b19;--mut:#5f5c56;--line:#dedbd4;--fix:#a3341a;--advice:#8a6410;--good:#2a6b45;--acc:#1f5f8b}
@media (prefers-color-scheme:dark){:root{--bg:#17181a;--card:#202225;--ink:#ecebe7;--mut:#a8a59e;--line:#383a3e;--fix:#f0907a;--advice:#e3be68;--good:#7ccb9c;--acc:#7fb6dd}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,"PingFang SC","Helvetica Neue","Noto Sans CJK SC",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 22px 70px}h1{font-size:23px;margin:0 0 6px}h1 small{font-size:14px;font-weight:400;color:var(--mut);margin-left:8px}
h2{font-size:18px;margin:34px 0 10px}.mut{color:var(--mut)}.lead{margin:0 0 4px;color:var(--mut);max-width:980px}
.box,.card,table{background:var(--card);border:1px solid var(--line);border-radius:10px}.box{padding:14px 20px}.box ol{margin:6px 0 0;padding-left:22px}.box li{margin:5px 0}
.wrap{overflow-x:auto}table{width:100%;border-collapse:separate;border-spacing:0}th,td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--line);font-size:14px;vertical-align:top}
tr:last-child td,tr:last-child th{border-bottom:0}thead th{color:var(--mut);font-weight:600;font-size:13px}td.c,tbody th{white-space:nowrap}
.lv-fix{color:var(--fix);font-weight:650}.lv-advice{color:var(--advice);font-weight:650}.lv-tip{color:var(--mut);font-weight:650}.lv-good{color:var(--good);font-weight:650}
.card{padding:18px 20px;margin-top:16px}.card h3{margin:0;font-size:17px}.card h3 small{font-weight:400;color:var(--mut);font-size:13.5px;margin-left:8px}
.meta{margin:3px 0 4px;font-size:13.5px;color:var(--mut)}.one{margin:0 0 12px}
.grid{display:grid;grid-template-columns:minmax(280px,11fr) 9fr;gap:22px;align-items:start}@media (max-width:900px){.grid{grid-template-columns:1fr}}
.pic img{width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px;display:block}
ul.items{list-style:none;margin:0;padding:0}.it{padding:10px 0;border-top:1px solid var(--line)}.it:first-child{border-top:0;padding-top:0}.it p{margin:4px 0 0}
.hd{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline}.chip{font-size:12px;border:1px solid var(--line);border-radius:999px;padding:0 8px;color:var(--mut);white-space:nowrap}
.fx b{font-size:12.5px;color:var(--acc);margin-right:8px}details{margin-top:10px;border-top:1px solid var(--line);padding-top:8px}summary{cursor:pointer;font-size:13.5px;color:var(--mut)}details ul.items{margin-top:8px}footer{margin-top:30px;font-size:13px;color:var(--mut)}
"""


def build_figures_html(result: dict[str, Any], pdf_path: str | Path, *, lang: str = "en") -> str:
    """A self-contained HTML page: what to change first, a table of all figures, and each figure beside its findings."""
    lang = _lang(lang)
    text, levels = TEXT[lang], _TEXT[lang]["levels"]
    esc = html.escape
    parts = [f"<h1>{esc(text['title'])}<small>{esc(result['candidate'])}</small></h1>", f'<p class="lead">{esc(_scope_line(result, lang))}</p>']
    if not result["figures"]:
        parts.append(f"<p>{esc(text['none'])}</p>")
    first = _first_things(result, lang)
    if result.get("review"):
        rows = "".join(f'<li><span class="lv-{level}">{esc(headline)}</span> <span class="mut">{esc(detail)}</span></li>' for level, headline, detail in first)
        parts.append(f'<h2>{esc(text["first"])}</h2><div class="box">' + (f"<ol>{rows}</ol>" if rows else f'<span class="mut">{esc(text["nothing_first"])}</span>') + "</div>")
    table, cards = [], []
    passes = (result.get("review") or {}).get("passes", 1)
    appendix = set((result.get("review") or {}).get("appendix", []))

    def listing(items: list[dict[str, Any]]) -> str:
        out = ""
        for item in items:
            fix = f'<p class="fx"><b>{esc(text["how"])}</b>{esc(item["fix"])}</p>' if item["fix"] else ""
            once = f'<span class="chip">{esc(text["once"])}</span>' if item["one_pass"] else ""
            out += (
                f'<li class="it"><div class="hd"><span class="lv-{item["level"]}">{ICONS[item["level"]]} {esc(levels[item["level"]])}</span><b>{esc(item["name"])}</b>'
                f'<span class="chip">{esc(text["categories"][item["category"]])}</span><span class="chip">{esc(text[item["source"]])}</span>{once}</div><p>{esc(item["detail"])}</p>{fix}</li>'
            )
        return out

    def folded(title: str, items: list[dict[str, Any]]) -> str:
        return f'<details><summary>{esc(title.format(n=len(items)))}</summary><ul class="items">{listing(items)}</ul></details>' if items else ""

    with pymupdf.open(str(pdf_path)) as doc:
        for figure in result["figures"]:
            review = figure.get("review")
            shown, tips, rest, once_only = (figure_items(figure, lang, part, passes) for part in ("shown", "tips", "left_out", "one_pass_only"))
            role = text["roles"][review["role"]] if review else text["not_reviewed"]
            cells = ""
            for level in _category_cells(figure, lang):
                if level == "?":
                    cells += f'<td class="c mut">{esc(text["not_measured"])}</td>'
                else:
                    cells += f'<td class="c lv-{level}">{ICONS[level]} {esc(levels[level])}</td>' if level else '<td class="c mut">—</td>'
            where = f'{figure["page"]} <span class="chip">{esc(text["appendix"])}</span>' if figure["number"] in appendix else str(figure["page"])
            table.append(
                f'<tr><th><a href="#figure-{figure["number"]}">{esc(text["figure"].format(number=figure["number"]))}</a></th><td class="c">{where}</td>'
                f'<td class="c">{esc(role)}</td><td>{esc(review["one_line"] if review else "")}</td>{cells}</tr>'
            )
            page = doc[figure["page"] - 1]
            clip = figure_clip(page, figure)
            dpi = min(IMAGE_DPI, int(72 * IMAGE_MAX_WIDTH / max(clip.width, 1)))
            picture = base64.b64encode(page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False).tobytes("jpeg", jpg_quality=82)).decode("ascii")
            lettering, contrast = figure.get("lettering"), figure.get("contrast")
            meta = [text["page"].format(page=figure["page"]) + (f" ({text['appendix']})" if figure["number"] in appendix else "")]
            meta.append(text["lettering"].format(median=lettering["median_pt"], smallest=lettering["smallest_pt"]) if lettering else text["no_lettering"])
            if contrast:
                meta.append(text["contrast"].format(ratio=contrast["lowest_ratio"]))
            if figure.get("images"):
                meta.append(text["image"].format(dpi=figure["images"][0]["dpi"]))
            listed = listing(shown)
            if not shown:
                listed += f'<li class="it"><p class="mut">{esc(text["clean"])}</p></li>'
            if review and review["strength"]:
                listed += f'<li class="it"><div class="hd"><span class="lv-good">✓ {esc(text["good"])}</span><span>{esc(review["strength"])}</span></div></li>'
            extra = folded(text["tips"], tips) + folded(text["left_out"], rest) + folded(text["one_pass_only"], once_only)
            cards.append(
                f'<section class="card" id="figure-{figure["number"]}"><h3>{esc(text["figure"].format(number=figure["number"]))}<small>{esc(role)}</small></h3>'
                f'<p class="meta">{esc(" · ".join(meta))}</p>' + (f'<p class="one">{esc(review["one_line"])}</p>' if review and review["one_line"] else "") +
                f'<div class="grid"><div class="pic"><img alt="{esc(text["figure"].format(number=figure["number"]))}" src="data:image/jpeg;base64,{picture}"></div>'
                f'<div><ul class="items">{listed}</ul>{extra}</div></div></section>'
            )
    if table:
        head = "".join(f"<th>{esc(column)}</th>" for column in text["columns"] + [text["categories"][c] for c in CATEGORIES])
        parts.append(f'<h2>{esc(text["inventory"])}</h2><div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(table)}</tbody></table></div>')
    parts += cards
    notes = [_TEXT[lang]["notes"], text["contrast_note"]]
    if result["captions_not_located"]:
        notes.insert(0, text["missed"].format(numbers=", ".join(str(n) for n in result["captions_not_located"])))
    parts.append("<footer>" + "<br>".join(esc(note) for note in notes) + "</footer>")
    return (
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(text['title'])}: {esc(result['candidate'])}</title><style>{_CSS}</style></head><body><main>{''.join(parts)}</main></body></html>"
    )
