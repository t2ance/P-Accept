"""Figure check, model-assisted layer: a fixed checklist answered by a vision model.

This layer is off unless asked for. The model sees the figures of the candidate paper and its abstract,
answers the same checklist for every figure, and fixed rules then pick at most a few findings per figure.
Nothing here feeds P(Accept).

The module has three parts, in the order they run:

1. `build_request` renders each figure with its caption to an image and writes the input for the model.
2. `run_review` sends the checklist (`prompts/figure_review_v1.md`) and the images to the model, once per
   pass, and `parse_answers` checks that each answer has the expected shape.
3. `apply_review` merges the passes with the measured findings and selects what is shown.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore
from p_accept.evaluators.subagent import SubagentTasksPending
from p_accept.resources import bundled_path

STAGE = "figure_review"
PROMPT_FILE = "figure_review_v1.md"
SCOPES = ("first", "main", "all")
MAX_FIGURES_PER_REVIEW = 12  # one request sees all its figures at once, so that it can compare them
ANSWER_ATTEMPTS = 2  # how often the model is asked before a malformed answer ends the review

ROLES = ("result_plot", "qualitative", "overview", "illustration", "table_like")
STATUSES = ("problem", "ok", "na", "unclear")

# code: (category, level). Levels as in the measured layer: fix, advice, tip.
CHECKS: dict[str, tuple[str, str]] = {
    "C1": ("content", "tip"),  # shown only when no figure explains the method, see `apply_review`
    "C2": ("content", "advice"),
    "C3": ("content", "advice"),
    "C4": ("content", "advice"),
    "C5": ("content", "advice"),
    "C6": ("content", "fix"),
    "C7": ("content", "advice"),
    "C8": ("content", "tip"),
    "L3": ("legibility", "advice"),  # raised to "fix" when the measured colors look alike, see `apply_review`
    "S1": ("consistency", "fix"),
    "S4": ("consistency", "advice"),
    "A1": ("layout", "advice"),
    "A2": ("layout", "advice"),
    "A3": ("layout", "advice"),
    "A4": ("layout", "tip"),
    "A5": ("layout", "advice"),
    "A6": ("layout", "advice"),
    "A7": ("layout", "tip"),
    "A8": ("layout", "tip"),
    "A9": ("layout", "advice"),
    "A10": ("layout", "tip"),
}
PAPER_CHECKS = ("P1", "P2")
# Measured findings take part in the same ranking; they all belong to the legibility category.
MEASURED = {
    "small_text": "legibility",
    "low_contrast_text": "legibility",
    "low_resolution_image": "legibility",
    "confusable_colors": "legibility",
    "type3_font": "legibility",
}
# Which finding comes first when a figure has more than fit. Within a level, earlier means shown first.
PRIORITY = [
    "C6", "small_text", "S1", "L3", "C1", "C3", "C2", "C5", "C4", "A1", "A3", "A6", "C7", "A9", "A2", "A5", "S4",
    "low_contrast_text", "low_resolution_image", "A4", "A7", "A8", "A10", "C8", "confusable_colors", "type3_font",
]  # fmt: skip
LEVEL_RANK = {"fix": 0, "advice": 1, "tip": 2}
MAX_FINDINGS_PER_FIGURE = 5  # fixes and advice
MAX_TIPS_PER_FIGURE = 2  # listed apart from them
MAX_PAPER_FINDINGS = 5
EITHER_PASS = ("C6",)  # an error in the figure's text is shown even if only one pass caught it
EXPLAINS_METHOD = ("overview", "illustration")

CROP_DPI = 200
CROP_MAX_WIDTH = 1600  # pixels; wide enough to read tick labels, small enough to keep the request cheap
ABSTRACT_CHARS = 2500


def prompt_text(lang: str = "en") -> str:
    """The checklist prompt, with the language the model should answer in."""
    text = bundled_path("prompts", PROMPT_FILE).read_text(encoding="utf-8")
    language, limit = ("Simplified Chinese", "60 characters") if lang == "zh" else ("English", "30 words")
    return text.replace("{language}", language).replace("{limit}", limit)


def find_abstract(doc: pymupdf.Document) -> str:
    """The abstract, read from the first two pages; the start of page 1 if no heading is found."""
    lines: list[str] = []
    for index in range(min(2, len(doc))):
        lines += [line.strip() for line in doc[index].get_text().splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"\d{1,4}", line)]  # drop margin line numbers
    start = next((i for i, line in enumerate(lines) if re.match(r"abstract\b", line, re.IGNORECASE)), None)
    if start is None:
        return " ".join(lines)[:ABSTRACT_CHARS]
    body: list[str] = [re.sub(r"^abstract[\s.:—-]*", "", lines[start], flags=re.IGNORECASE)]
    for line in lines[start + 1 :]:
        if re.match(r"(1|I)\.?\s+introduction\b", line, re.IGNORECASE) or re.fullmatch(r"introduction", line, re.IGNORECASE):
            break
        body.append(line)
    return " ".join(part for part in body if part)[:ABSTRACT_CHARS]


def references_page(doc: pymupdf.Document) -> int | None:
    """1-based number of the page on which the reference list starts, or None."""
    for index in range(len(doc)):
        for line in doc[index].get_text().splitlines():
            if re.fullmatch(r"\s*(references|bibliography)\s*", line, re.IGNORECASE):
                return index + 1
    return None


def figures_in_scope(result: dict[str, Any], doc: pymupdf.Document, scope: str) -> list[dict[str, Any]]:
    """`first`: Figure 1 only. `main`: figures up to the reference list. `all`: every located figure."""
    figures = result["figures"]
    if scope == "first":
        return [figure for figure in figures if figure["number"] == 1] or figures[:1]
    if scope == "main":
        last = references_page(doc)
        if last is not None:
            figures = [figure for figure in figures if figure["page"] <= last] or figures
    return figures[:MAX_FIGURES_PER_REVIEW]


def _measured_hints(figure: dict[str, Any]) -> dict[str, Any]:
    """The measured facts the model is told to trust over its own impression."""
    hints: dict[str, Any] = {}
    lettering = figure.get("lettering")
    if lettering:
        hints["lettering_pt"] = {"median": lettering["median_pt"], "smallest": lettering["smallest_pt"], "share_below_6pt": lettering["share_below_6pt"]}
    contrast = figure.get("contrast")
    if contrast:
        hints["lowest_text_contrast"] = {"ratio": contrast["lowest_ratio"], "text_on_background": contrast["lowest_pair"]}
    if figure.get("images"):
        hints["largest_image_dpi"] = figure["images"][0]["dpi"]
    pairs = (figure.get("colors") or {}).get("confusable_pairs") or []
    hints["color_pairs_that_look_alike"] = [pair["colors"] for pair in pairs]
    return hints


def figure_clip(page: pymupdf.Page, figure: dict[str, Any]) -> pymupdf.Rect:
    """The area of a figure together with its whole caption."""
    box = pymupdf.Rect(figure["bbox"])
    left, right, bottom = box.x0, box.x1, box.y1
    below = pymupdf.Rect(0, box.y1 - 4, page.rect.width, min(box.y1 + 260, page.rect.height))
    start = page.search_for(figure["caption"][:40], clip=below)
    if start:
        for block in page.get_text("blocks", clip=below):
            rect = pymupdf.Rect(block[:4])
            if rect.intersects(start[0]):  # the caption's own block: all of its lines
                left, right, bottom = min(left, rect.x0), max(right, rect.x1), max(bottom, rect.y1)
    return pymupdf.Rect(left - 6, box.y0 - 2, right + 6, bottom + 6) & page.rect  # tight at the top: a table may sit just above


def build_request(pdf_path: str | Path, result: dict[str, Any], out_dir: str | Path, *, scope: str = "main") -> dict[str, Any]:
    """Render the figures in scope (with their captions) into `out_dir` and return the input for the model.

    `result` is what `check_figures` returned for the same PDF. The returned dict is also written to
    `out_dir/input.json`; image paths in it are file names inside `out_dir`.
    """
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(pdf_path)) as doc:
        chosen = figures_in_scope(result, doc, scope)
        entries = []
        for figure in chosen:
            page = doc[figure["page"] - 1]
            clip = figure_clip(page, figure)
            dpi = min(CROP_DPI, int(72 * CROP_MAX_WIDTH / max(clip.width, 1)))
            name = f"figure_{figure['number']:02d}.png"
            page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False).save(str(out_dir / name))
            entries.append({"num": figure["number"], "page": figure["page"], "image": name, "caption": figure["caption"], "measured": _measured_hints(figure)})
        last = references_page(doc)
        for entry in entries:
            entry["after_references"] = last is not None and entry["page"] > last
        request = {"paper": pdf_path.stem, "abstract": find_abstract(doc), "scope": scope, "figures": entries}
    (out_dir / "input.json").write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding="utf-8")
    return request


def parse_answers(parsed: Any, numbers: list[int]) -> dict[str, Any]:
    """Check one pass of answers against the expected shape and return it in a fixed form.

    Raises ValueError when a figure is missing or a role or status is unknown. A `problem` without
    evidence is turned into `unclear`: the checklist only counts problems the model can point to.
    """
    if not isinstance(parsed, dict) or not isinstance(parsed.get("figures"), list):
        raise ValueError("The answer must be a JSON object with a `figures` list.")
    given: dict[int, dict[str, Any]] = {}
    for entry in parsed["figures"]:
        if isinstance(entry, dict) and str(entry.get("num", "")).strip().isdigit():
            given[int(entry["num"])] = entry
    missing = [number for number in numbers if number not in given]
    if missing:
        raise ValueError(f"The answer has no entry for figure {missing}.")

    def checked(answer: Any, statuses: tuple[str, ...], where: str) -> dict[str, Any]:
        answer = answer if isinstance(answer, dict) else {}
        status = str(answer.get("status", "")).strip().lower()
        if status not in statuses:
            raise ValueError(f"{where}: status must be one of {', '.join(statuses)}.")
        evidence = str(answer.get("evidence") or "").strip()
        if status == "problem" and not evidence:
            status = "unclear"
        is_problem = status == "problem"
        return {"status": status, "evidence": evidence if is_problem else "", "fix": str(answer.get("fix") or "").strip() if is_problem else ""}

    figures = []
    for number in numbers:
        entry = given[number]
        role = str(entry.get("role", "")).strip()
        if role not in ROLES:
            raise ValueError(f"Figure {number}: role must be one of {', '.join(ROLES)}.")
        answers = entry.get("checks") if isinstance(entry.get("checks"), dict) else {}
        figures.append(
            {
                "num": number,
                "role": role,
                "one_line": str(entry.get("one_line") or "").strip(),
                "strength": str(entry.get("strength") or "").strip(),
                "checks": {code: checked(answers.get(code), STATUSES, f"Figure {number}, check {code}") for code in CHECKS},
            }
        )
    paper = parsed.get("paper_level") if isinstance(parsed.get("paper_level"), dict) else {}
    paper_level = {}
    for code in PAPER_CHECKS:
        answer = paper.get(code) if isinstance(paper.get(code), dict) else {"status": "unclear"}
        item = checked(answer, ("problem", "ok", "unclear"), f"Paper-level check {code}")
        if code == "P2":
            listed = answer.get("figures") if isinstance(answer.get("figures"), list) else []
            item["figures"] = sorted({int(n) for n in listed if str(n).strip().isdigit() and int(n) in numbers})
            if item["status"] != "problem" or len(item["figures"]) < 2:
                item.update(status="ok" if item["status"] == "ok" else "unclear", evidence="", fix="", figures=[])
        paper_level[code] = item
    return {"figures": figures, "paper_level": paper_level}


def run_review(
    pdf_path: str | Path,
    result: dict[str, Any],
    evaluator: BaseOfflineEvaluator,
    *,
    work_dir: str | Path,
    scope: str = "main",
    passes: int = 1,
    lang: str = "en",
    checkpoint: CheckpointStore | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Ask the model `passes` times, each time independently. Returns the request and one answer per pass.

    Answers found in `checkpoint` are reused. With the host-subagent evaluator, missing answers are queued
    and SubagentTasksPending is raised: run the tasks, submit the responses, and call again.
    """
    if not getattr(evaluator, "supports_vision", False):
        raise RuntimeError(f"The figure review needs a model that reads images; {evaluator.provider}:{evaluator.model} does not.")
    work_dir = Path(work_dir)
    request = build_request(pdf_path, result, work_dir, scope=scope)
    numbers = [entry["num"] for entry in request["figures"]]
    if not numbers:
        return request, []
    system_prompt = prompt_text(lang)
    shown = [{"image_index": index + 1, **{k: v for k, v in entry.items() if k not in ("image", "after_references")}} for index, entry in enumerate(request["figures"])]
    user_prompt = "The figure images are attached in the same order as `figures`.\n" + json.dumps(
        {"paper": "candidate", "abstract": request["abstract"], "figures": shown}, ensure_ascii=False, indent=1
    )
    images = [work_dir / entry["image"] for entry in request["figures"]]
    digest = hashlib.sha256()
    for part in (system_prompt.encode("utf-8"), user_prompt.encode("utf-8"), *(image.read_bytes() for image in images)):
        digest.update(hashlib.sha256(part).digest())
    max_tokens = 900 * len(numbers) + 1200
    host = bool(getattr(evaluator, "is_host_subagent", False))
    answers: list[dict[str, Any]] = []
    for index in range(passes):
        key = CheckpointStore.make_key(STAGE, *CheckpointStore.evaluator_key_parts(evaluator), digest.hexdigest(), index)
        record = {"figures": numbers, "pass": index + 1}
        cached = checkpoint.get(key) if checkpoint is not None else None
        if cached is not None:
            try:
                answers.append(parse_answers(cached.get("answers"), numbers))
                continue
            except ValueError:
                pass  # a damaged record: ask again
        if host:
            evaluator.queue_task(  # type: ignore[attr-defined]
                cache_key=key, stage=STAGE, result_field="answers", system_prompt=system_prompt, user_prompt=user_prompt,
                image_paths=images, max_tokens=max_tokens, record_template=record,
            )  # fmt: skip
            continue
        answer, refused = None, None
        for _ in range(ANSWER_ATTEMPTS):  # a model now and then drops a figure or a field: ask once more
            response = evaluator.complete_json(system_prompt, user_prompt, image_paths=images, max_tokens=max_tokens)
            if not (response.metadata or {}).get("vision_used", True):
                raise RuntimeError(f"{evaluator.provider}:{evaluator.model} answered without reading the images, so the figure review was not run.")
            try:
                answer = parse_answers(response.parsed, numbers)
                break
            except ValueError as error:
                refused = error
        if answer is None:
            raise ValueError(f"the model's answer did not have the expected shape ({refused})")
        if checkpoint is not None:
            checkpoint.put(key, {**record, "answers": answer})
        answers.append(answer)
    if host and len(answers) < passes:
        raise SubagentTasksPending(STAGE, evaluator.consume_pending_tasks())  # type: ignore[attr-defined]
    return request, answers


def _select(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the findings of one figure into those shown, the tips listed apart, and the rest.

    Shown: at most MAX_FINDINGS_PER_FIGURE fixes and advice, most serious first. Tips never take one of
    these places; at most MAX_TIPS_PER_FIGURE are kept beside them.
    """
    items = sorted(items, key=lambda item: (LEVEL_RANK[item["level"]], PRIORITY.index(item["code"])))
    main = [item for item in items if item["level"] != "tip"]
    tips = [item for item in items if item["level"] == "tip"]
    shown, rest = main[:MAX_FINDINGS_PER_FIGURE], main[MAX_FINDINGS_PER_FIGURE:]
    layout = next((item for item in rest if item["category"] == "layout"), None)
    if layout is not None and shown[-1]["level"] != "fix" and not any(item["category"] == "layout" for item in shown):
        rest.remove(layout)  # keep one place for a layout finding when the figure has one
        rest.insert(0, shown[-1])
        shown[-1] = layout
    return shown, tips[:MAX_TIPS_PER_FIGURE], rest + tips[MAX_TIPS_PER_FIGURE:]


def apply_review(
    result: dict[str, Any], answers: list[dict[str, Any]], *, scope: str = "main", model: str = "", appendix: tuple[int, ...] | list[int] = ()
) -> dict[str, Any]:
    """Merge the model's answers into `result` (the output of `check_figures`) and select what each figure shows.

    With several passes, a model finding is shown only if every pass reports it; what only some reported
    is kept aside under `one_pass_only`. The checks in EITHER_PASS are the exception. Measured findings are
    always kept. `appendix` lists the figures that come after the reference list. Returns `result`.
    """
    if not answers:
        return result
    passes = [{entry["num"]: entry for entry in answer["figures"]} for answer in answers]
    reviewed = sorted(passes[0])
    method_is_shown = any(passes[0][number]["role"] in EXPLAINS_METHOD for number in reviewed)
    # Whether a figure is missing, or which figures to merge, cannot be judged from Figure 1 alone.
    whole_paper = scope != "first" and len(reviewed) > 1
    for figure in result["figures"]:
        number = figure["number"]
        if number not in passes[0]:
            continue
        per_pass = [one[number] for one in passes]
        first = per_pass[0]
        flagged = [{code for code in CHECKS if entry["checks"][code]["status"] == "problem"} for entry in per_pass]
        reported = Counter(code for codes in flagged for code in codes)
        kept = set.intersection(*flagged) | {code for code in EITHER_PASS if reported[code]}
        dropped = {"C1"} if method_is_shown or not whole_paper else set()  # a results plot may open a paper that also shows its method
        measured_pairs = bool((figure.get("colors") or {}).get("confusable_pairs"))
        items = [
            {"code": finding["code"], "level": finding["level"], "category": MEASURED[finding["code"]], "source": "measured", "finding": finding}
            for finding in figure["findings"]
        ]
        color_statuses = {entry["checks"]["L3"]["status"] for entry in per_pass}
        if color_statuses <= {"problem"} or color_statuses <= {"ok", "na"}:
            # The model settled whether color is the only cue, so the measured tip adds nothing.
            items = [item for item in items if item["code"] != "confusable_colors"]

        def model_item(code: str, entry: dict[str, Any]) -> dict[str, Any]:
            level = ("fix" if measured_pairs else "advice") if code == "L3" else CHECKS[code][1]
            answer = entry["checks"][code]
            return {"code": code, "level": level, "category": CHECKS[code][0], "source": "model", "passes": reported[code], "evidence": answer["evidence"], "fix": answer["fix"]}

        for code in CHECKS:
            if code in kept - dropped:
                items.append(model_item(code, next(entry for entry, codes in zip(per_pass, flagged) if code in codes)))
        shown, tips, left_out = _select(items)
        figure["review"] = {
            "role": first["role"],
            "one_line": first["one_line"],
            "strength": first["strength"],
            "shown": shown,
            "tips": tips,
            "left_out": left_out,
            "one_pass_only": [model_item(code, entry) for entry, codes in zip(per_pass, flagged) for code in CHECKS if code in codes - kept - dropped],
        }
    paper_level = []
    for code in PAPER_CHECKS:
        if whole_paper and all(answer["paper_level"][code]["status"] == "problem" for answer in answers):
            paper_level.append({"code": code, **answers[0]["paper_level"][code]})
    # What to change first: findings in the main body before those in the appendix, fixes before advice.
    counts: dict[str, list[int]] = {}  # per code: figures with a fix / with advice in the main body, then in the appendix
    where: dict[str, list[int]] = {}
    for figure in result["figures"]:
        for item in (figure.get("review") or {}).get("shown", []):
            slot = (2 if figure["number"] in appendix else 0) + (0 if item["level"] == "fix" else 1)
            counts.setdefault(item["code"], [0, 0, 0, 0])[slot] += 1
            where.setdefault(item["code"], []).append(figure["number"])
    top = sorted(counts, key=lambda code: ([-n for n in counts[code]], PRIORITY.index(code)))[:MAX_PAPER_FINDINGS]
    result["review"] = {
        "scope": scope,
        "passes": len(answers),
        "model": model,
        "figures": reviewed,
        "appendix": sorted(number for number in reviewed if number in appendix),
        "paper_level": paper_level,
        "top": [{"code": code, "level": "fix" if counts[code][0] or counts[code][2] else "advice", "figures": where[code]} for code in top],
    }
    result["model_calls"] = len(answers)
    return result
