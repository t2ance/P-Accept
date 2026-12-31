"""Blind preprocessing, sanitization, cryptographic shuffling, and leakage auditing.

Ensures zero leakage of author identities, affiliations, venues, publication status,
copyright blocks, award badges, URLs, emails, or OpenReview decisions into evaluator prompts.
"""

from __future__ import annotations

import json
import re
import secrets
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# ---------------------------------------------------------------------------
# Leakage audit patterns (must have ZERO matches after sanitization)
# ---------------------------------------------------------------------------

AUDIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "venue_banner": re.compile(
        r"(?i)\b(?:"
        r"published\s+as\s+a\s+conference\s+paper|"
        r"under\s+review\s+as\s+a\s+conference\s+paper|"
        r"accepted\s+(?:at|to|for\s+publication\s+in)|"
        r"proceedings\s+of\s+the(?:\s+\d+(?:st|nd|rd|th))?|"
        r"international\s+symposium\s+on\s+computer\s+architecture|"
        r"architectural\s+support\s+for\s+programming\s+languages|"
        r"international\s+symposium\s+on\s+microarchitecture|"
        r"high[- ]performance\s+computer\s+architecture|"
        r"international\s+conference\s+on\s+learning\s+representations|"
        r"neural\s+information\s+processing\s+systems|"
        r"international\s+conference\s+on\s+machine\s+learning|"
        r"medical\s+image\s+computing\s+and\s+computer[- ]assisted\s+intervention"
        r")\b"
    ),
    "venue_acronym": re.compile(
        r"\b(?:ICLR|NeurIPS|NIPS|ICML|ISCA|ASPLOS|HPCA|CVPR|ECCV|ICCV|EMNLP|OSDI|SOSP|SIGMOD|VLDB|ISSCC|ICCAD|AAAI|IJCAI|KDD|SIGGRAPH|USENIX|NDSS|MICCAI)\b|"
        # These are also everyday technical terms ("an 8-bit DAC", "the ACL table"), so they need a year: DAC '24, ACL 2023
        r"\b(?:MICRO|ACL|DAC|DATE|CHI|CCS)(?=[^\S\n]?[-–]?[^\S\n]?(?:['’][^\S\n]?\d{2}\b|(?:19|20)\d{2}\b))"
    ),
    "publisher_copyright": re.compile(
        r"(?i)(?:"
        r"©\s*\d{4}|"
        r"copyright\s*(?:©|\(c\))?\s*\d{4}|"
        r"permission\s+to\s+make\s+digital\s+or\s+hard\s+copies|"
        r"acm\s+reference\s+format|"
        r"authorized\s+licensed\s+use\s+limited\s+to|"
        r"acm\s+isbn|97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}|"
        r"\bdoi\s*[:/]?\s*10\.\d{4,9}/|"
        r"10\.(?:1145|1109)/\S+"
        r")"
    ),
    "award_or_decision": re.compile(
        r"(?i)\b(?:"
        r"(?:best\s+paper(?:\s+award|\s+nominee|\s+finalist)?|"
        r"outstanding\s+paper|"
        r"best\s+student\s+paper|"
        r"best\s+resource\s+paper|"
        r"best\s+social\s+impact|"
        r"young\s+scientist\s+award|"
        r"distinguished\s+paper|"
        r"distinguished\s+artifact\s+award|"
        r"honorable\s+mention|"
        r"oral\s+presentation|"
        r"spotlight\s+presentation|"
        r"artifacts?\s+(?:evaluated|available|functional|reusable)|"
        r"(?:artifact|reproducibility|best\s+paper|award)\s+badge|"
        r"accept\s*:\s*(?:poster|oral|spotlight))\b|"
        r"accept\s*\(\s*(?:poster|oral|spotlight)\s*\)"
        r")"
    ),
    "arxiv_stamp": re.compile(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b"),
    "email": re.compile(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"(?i)(?:https?://\S+|www\.\S+|github\.com/\S+|huggingface\.co/\S+|gitlab\.com/\S+|[\w.-]+\.github\.io\b)"),
}

# Line-wrapped URLs: "https:\n//..." and URLs broken after "/" or "-" ("https://github.com/\nuser/repo")
_WRAPPED_URL_RE = re.compile(
    r"(?i)https?:\s*\n\s*//\S+|"
    r"(?:https?://|www\.|(?:github|gitlab|huggingface)\.(?:com|co)/|[\w.-]+\.github\.io)\S*[/-][^\S\n]*\n[^\S\n]*\S+"
)
_BARE_YEAR_LINE_RE = re.compile(r"^\s*(?:19|20)\d{2}\.?\s*$")

# Patterns stripped during sanitization
_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)^\s*(?:published|under\s+review|preprint|accepted)\s+as\s+a\s+conference\s+paper.*$"),
    re.compile(r"(?i)^\s*preprint\.?\s*(?:under\s+review|work\s+in\s+progress)?\.?\s*$"),
    re.compile(r"(?i)^\s*(?:ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|OSDI|SOSP|DAC|MICCAI)\s*[’'\-]?\s*\d{2,4}.*$"),
    re.compile(r"(?i)^\s*\d{4}\s+(?:IEEE|ACM)\b.*$"),
    re.compile(r"(?i)^\s*(?:(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?|(?-i:Keywords|KEYWORDS)\s*(?:[:.—–-]|$)).*$"),
    re.compile(r"(?i)^.*\bACM,\s+New\s+York,\s+NY,\s+USA\b.*$"),
    re.compile(r"(?i)^\s*\d{4},\s+[A-Za-z\-\s]+,\s+(?:USA|Netherlands|Japan|Republic of Korea|Korea|Germany|France|Canada|China|Italy|Spain|United Kingdom|UK|Austria|Switzerland)\..*$"),
    re.compile(r"(?i)^\s*Permission\s+to\s+make\s+digital\s+or\s+hard\s+copies.*$"),
    re.compile(r"(?i)^\s*(?:©|Copyright)\s*(?:\d{4}|by\s+the\s+author).*$"),
    re.compile(r"(?i)^\s*Authorized\s+licensed\s+use\s+limited\s+to.*$"),
    re.compile(r"(?i)^\s*(?:ACM\s+)?ISBN\b.*$"),
    re.compile(r"(?i)^\s*(?:https?://)?(?:dx\.)?doi\.org/\S+.*$"),
    re.compile(r"(?i)^\s*arXiv\s*:\s*\d{4}\.\d{4,5}.*$"),
    re.compile(r"(?i)^\s*Manuscript\s+submitted\s+to\s+ACM.*$"),
    re.compile(r"(?i)^\s*This\s+work\s+is\s+licensed\s+under\s+a\s+Creative\s+Commons.*$"),
    re.compile(r"(?i)^\s*(?:Best\s+Paper|Outstanding\s+Paper|Best\s+Student\s+Paper|Best\s+Resource\s+Paper|Best\s+Social\s+Impact|Young\s+Scientist\s+Award|Distinguished\s+Paper|Distinguished\s+Artifact\s+Award|Honorable\s+Mention|Artifacts?\s+(?:Evaluated|Available|Functional|Reusable)).*$"),
    re.compile(r"(?i)^.*\bsubmission\s*#?\d+.*(?:confidential|do\s+not\s+distribute).*$"),
    re.compile(r"(?i)^\s*[\*∗†‡§¶]?\s*(?:the\s+)?authors?\s+contributed\s+equally.*$"),
    _BARE_YEAR_LINE_RE,  # orphan bare year lines (e.g. "2027.")
    # Note: bare page numbers are stripped geometrically in page top/bottom margins inside
    # blind_pdf_file() rather than globally here, so stacked LaTeX fraction denominators
    # (e.g. "\gamma / 2" extracted as "γ\n2") inside display equations are never deleted.
]
_VISUAL_LINE_DROP_PATTERNS: list[re.Pattern[str]] = [
    p for p in _LINE_DROP_PATTERNS if p is not _BARE_YEAR_LINE_RE
]

# Section headers that terminate the main body (everything from here onward is stripped)
_SPACED_TERMINAL_HEADERS = "|".join(
    r"[^\S\r\n]+".join(header)
    for header in ("references", "acknowledgments", "acknowledgements", "appendix", "bibliography")
)
_TERMINAL_SECTION_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*\r?\n[^\S\r\n]*)?"
    r"(?:#{1,4}[^\S\r\n]*|\*{2}[^\S\r\n]*|(?:\d+(?:\.\d+)*|[IVX]+)\.?[^\S\r\n]*)?"
    r"(?P<header>"
    r"(?:"
    r"acknowledg(?:e)?ments?(?:\s+and\s+disclosure\s+of\s+funding)?|"
    r"references|bibliography|"
    r"funding(?:\s+and\s+acknowledg(?:e)?ments?)?|"
    r"author\s+contributions?|"
    r"competing\s+interests?|"
    r"ethics\s+statement|"
    r"impact\s+statement|"
    r"reproducibility\s+statement|"
    r"broader\s+impact|"
    r"artifact\s+appendix|"
    r"(?:neurips\s+)?paper\s+checklist|"
    r"appendix\b|"
    rf"{_SPACED_TERMINAL_HEADERS}"
    r")[^\S\r\n]*(?:\*{2})?[^\S\r\n]*[:.]?[^\S\r\n]*)\r?$"
)
_INLINE_TERMINAL_SECTION_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?:(?:REFERENCES|ACKNOWLEDG(?:E)?MENTS)[:.]?|Acknowledg(?:e)?ments?[:.])[^\S\r\n]+\S"
)

# Abstract header detector. The LNCS run-in form "Abstract. We ..." is matched case-sensitively
# so a wrapped body line starting with "abstract. " is never taken as the heading.
_ABSTRACT_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?"
    r"(?:abstract(?:\*{2})?\s*(?:[—–:\-]\s*|\n|$)|(?-i:Abstract|ABSTRACT)\.\s+)"
)


@dataclass
class RawPaper:
    """Unblinded paper record prior to sanitization."""

    paper_id: str
    title: str
    raw_text: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    source_path: str = ""
    venue: str = ""
    year: int | None = None
    label: str = ""  # e.g., 'accept', 'reject', 'best_paper', 'regular', 'candidate'
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlindedPaper:
    """Sanitized, anonymized paper safe to pass to an offline evaluator."""

    anon_id: str
    blind_text: str
    char_count: int
    audit_passed: bool
    audit_findings: list[str] = field(default_factory=list)
    visibility: dict[str, Any] = field(default_factory=dict)


@dataclass
class SealedPool:
    """A shuffled blind cohort plus its sealed identity map (never passed to evaluator)."""

    papers: list[BlindedPaper]
    key_map: dict[str, dict[str, Any]]  # anon_id -> ground truth info
    candidate_anon_id: str | None = None

    def save(self, arena_dir: str | Path, sealed_dir: str | Path | None = None) -> tuple[Path, Path]:
        """Write blind papers to `arena_dir` and sealed ground-truth map to `sealed_dir`."""
        arena = Path(arena_dir)
        arena.mkdir(parents=True, exist_ok=True)
        sealed = Path(sealed_dir) if sealed_dir else arena.parent / f"{arena.name}_sealed"
        sealed.mkdir(parents=True, exist_ok=True)

        for p in self.papers:
            (arena / f"{p.anon_id}.md").write_text(p.blind_text, encoding="utf-8")

        manifest_path = sealed / "sealed_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "candidate_anon_id": self.candidate_anon_id,
                    "key_map": self.key_map,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return arena, manifest_path


def _detect_pdf_title_and_authors(doc: pymupdf.Document) -> tuple[str, list[str]]:
    """Extract PDF title (metadata or largest-font Page 0 spans) and metadata author names."""
    meta = doc.metadata or {}
    meta_title = (meta.get("title") or "").strip()
    if not meta_title and len(doc):
        lines: list[tuple[str, float]] = []
        for block in doc[0].get_text("dict", sort=True)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                if re.match(r"^(abstract|(?:1\.?\s+)?introduction)\b", text, re.I):
                    break
                if not _looks_like_banner_or_venue(text):
                    lines.append((text, max(s["size"] for s in spans)))
            else:
                continue
            break

        if lines:
            largest = max(size for _, size in lines)
            if any(size < largest - 0.5 for _, size in lines):
                meta_title = " ".join(text for text, size in lines if size >= largest - 0.5)

    meta_authors: list[str] = []
    meta_author_str = (meta.get("author") or "").strip()
    if meta_author_str:
        cleaned_meta = re.sub(r"\([^)]*\)", "", meta_author_str)
        for part in re.split(r"[,;&]|\band\b", cleaned_meta):
            name = part.strip()
            if 2 <= len(name.split()) <= 5 and len(name) >= 5:
                meta_authors.append(name)
    return meta_title, meta_authors


def _margin_number_lines(page: pymupdf.Page) -> dict[tuple[int, int], pymupdf.Rect]:
    """Map (block_no, line_no) -> bbox for bare 1-4 digit lines outside the body text column.

    These are submission line numbers. The body text column is the horizontal extent of all other text
    on the page. LaTeX lineno often puts the numbers inside the body text block as separate lines, so
    they are found per line rather than per block.
    """
    lines: dict[tuple[int, int], list[Any]] = {}
    for w in page.get_text("words") or []:
        lines.setdefault((int(w[5]), int(w[6])), []).append(w)
    numbers = {key: ws[0] for key, ws in lines.items() if len(ws) == 1 and re.fullmatch(r"\d{1,4}", str(ws[0][4]))}
    others = [w for key, ws in lines.items() if key not in numbers for w in ws]
    if not others:
        return {}
    body_x0 = min(float(w[0]) for w in others)
    body_x1 = max(float(w[2]) for w in others)
    return {
        key: pymupdf.Rect(w[:4])
        for key, w in numbers.items()
        if float(w[2]) <= body_x0 or float(w[0]) >= body_x1
    }


# Page-1 author footnote line: a footnote marker, then "Work done during an internship at X", "Now at Y", ...
_AFFILIATION_FOOTNOTE_RE = re.compile(
    r"(?im)^[^\S\n]*[\*∗†‡§¶‖⋆]+[^\S\n]*"
    r"(?:(?:part\s+of\s+)?(?:this\s+)?work\s+(?:was\s+)?(?:done|performed|conducted|completed)\b|(?:now|currently)\s+(?:at|with)\b)"
)


def _extract_cleaned_pages(pdf_path: str | Path, max_pages: int = 50) -> tuple[list[str], list[str], str]:
    """Extract per-page geometry-cleaned PDF text alongside metadata title and authors."""
    doc = pymupdf.open(str(pdf_path))
    meta_title, meta_authors = _detect_pdf_title_and_authors(doc)

    page_blocks_text: list[list[str]] = []
    line_page_counts: Counter[str] = Counter()

    num_pages = min(len(doc), max_pages)
    for page_idx in range(num_pages):
        page = doc[page_idx]
        h = float(page.rect.height) or 792.0
        w = float(page.rect.width) or 612.0
        blocks = page.get_text("blocks")

        # On page 0, detect where the two-column body starts (Abstract / Intro) so right-column
        # figures or prose at the same height never sort ahead of the left-column Abstract.
        page0_body_y0: float | None = None
        if page_idx == 0:
            for b in blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                btxt = str(b[4]).strip()
                if re.match(r"(?i)^(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", btxt):
                    by0 = float(b[1])
                    if page0_body_y0 is None or by0 < page0_body_y0:
                        page0_body_y0 = by0

        # Text inside or below the top of a teaser figure above the Abstract is figure labels and caption
        # ("Instant NGP", "Ground Truth"), not the title/author preamble (as in _extract_pdf_known_authors).
        teaser_y0: float | None = None
        if page0_body_y0 is not None:
            fig_prims, tbl_prims = _collect_page0_visuals(page, w, h)
            teaser_y0 = min(
                (r.y0 for r in fig_prims + tbl_prims if r.width >= 0.20 * w and r.height >= 0.07 * h and r.y0 < page0_body_y0),
                default=None,
            )

        # Keep text blocks (type == 0), filter top/bottom margin running headers/footers on pages > 0
        kept: list[tuple[float, float, str]] = []
        seen_on_page: set[str] = set()
        margin_numbers = _margin_number_lines(page)
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            x0, y0, x1, y1, txt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])
            if margin_numbers:
                txt = "\n".join(ln for i, ln in enumerate(txt.split("\n")) if (int(b[5]), i) not in margin_numbers)
            txt_clean = txt.strip()
            if not txt_clean:
                continue

            # Geometric header/footer filter:
            # - On page 1 (idx 0): strip extreme top proceedings banner (y1 < 0.065*h) & bottom footer (y0 > 0.92*h)
            # - On pages 2+: strip top running headers (y1 < 0.085*h) & bottom footers (y0 > 0.915*h)
            is_bare_page_num = bool(re.match(r"^\s*\d{1,4}\s*$", txt_clean))
            if is_bare_page_num and (y1 < 0.12 * h or y0 > 0.87 * h):
                continue
            if page_idx == 0:
                if y1 < 0.065 * h and _looks_like_banner_or_venue(txt_clean):
                    continue
                if teaser_y0 is not None and teaser_y0 + 4.0 < y1 <= page0_body_y0:
                    continue
                if y0 > 0.91 * h and (
                    _looks_like_copyright_or_footer(txt_clean) or len(txt_clean) < 120
                ):
                    continue
                # ACM copyright box often sits bottom-left of page 1 (x1 < 0.55*w and y0 > 0.70*h)
                if y0 > 0.65 * h and _looks_like_copyright_or_footer(txt_clean):
                    continue
                # Author footnotes ("∗Work done during an internship at ...", "†Now at ...") name affiliations
                if y0 > 0.65 * h and _AFFILIATION_FOOTNOTE_RE.search(txt_clean):
                    continue
            else:
                if y1 < 0.088 * h:
                    continue
                if y0 > 0.915 * h:
                    continue

            kept.append((x0, x1, y0, txt_clean))

            for ln in txt_clean.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if 4 <= len(norm_ln) <= 120:
                    seen_on_page.add(norm_ln)

        for ln in seen_on_page:
            line_page_counts[ln] += 1

        # Detect whether this page is genuinely two-column before applying column-bucket sorting.
        # On single-column pages (ICLR, NeurIPS, arXiv theory preprints), keep strict top-to-bottom
        # y0 reading order so centered short display equations stay inline with their paragraphs!
        preamble_cutoff = (page0_body_y0 - 0.005 * h) if page0_body_y0 is not None else (0.24 * h)
        left_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 < 0.45 * w
            and x1 < 0.55 * w
            and len(txt_clean) >= 80
        )
        right_prose = sum(
            1
            for x0, x1, y0, txt_clean in kept
            if (page_idx > 0 or y0 >= preamble_cutoff)
            and x0 > 0.46 * w
            and len(txt_clean) >= 80
        )
        is_two_col_page = left_prose >= 2 and right_prose >= 2

        ordered: list[tuple[int, float, str]] = []
        for x0, x1, y0, txt_clean in kept:
            if not is_two_col_page:
                col_key = 0
            else:
                is_left = x0 < 0.45 * w and x1 < 0.56 * w
                is_right = x0 > 0.44 * w
                col_key = 0 if (not is_left and not is_right) else (1 if is_left else 2)
                if page_idx == 0 and y0 < preamble_cutoff:
                    col_key = 0
            ordered.append((col_key, y0, txt_clean))
        ordered.sort(key=lambda t: (t[0], t[1]))

        page_blocks_text.append([t[2] for t in ordered])

    doc.close()

    # Drop any line repeated across >= 3 pages (running headers / footers that survived geometric bounds)
    repeated_lines = {ln for ln, cnt in line_page_counts.items() if cnt >= 3}

    out_pages: list[str] = []
    for blocks in page_blocks_text:
        cleaned_blocks: list[str] = []
        for blk in blocks:
            lines = []
            for ln in blk.splitlines():
                norm_ln = re.sub(r"\s+", " ", ln).strip()
                if norm_ln in repeated_lines:
                    continue
                lines.append(ln)
            if lines:
                cleaned_blocks.append("\n".join(lines))
        out_pages.append("\n\n".join(cleaned_blocks))

    return out_pages, meta_authors, meta_title


def extract_pdf_text_geometry_clean(pdf_path: str | Path, max_pages: int = 50) -> tuple[str, list[str], str]:
    """Extract PDF text using PyMuPDF block geometry, stripping running headers/footers.

    Returns:
        (cleaned_text, detected_metadata_authors, detected_metadata_title)
    """
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(pdf_path, max_pages=max_pages)
    full_text = "\n\n".join(page for page in out_pages if page)
    # Rejoin hyphenated line breaks from two-column PDFs (e.g., "architec-\nture" -> "architecture")
    full_text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", full_text)
    return full_text, meta_authors, meta_title


def count_main_body_pages_from_pages(out_pages: list[str]) -> int:
    """Count PDF pages containing substantive main body before References/Appendix."""
    if not any(page.strip() for page in out_pages):
        return 0
    joined = "\n\n".join(out_pages)
    main_body, _, _ = split_body_and_technical_appendix(joined)
    main_end = len(main_body)
    offset = 0
    last_page = 1
    for idx, page_txt in enumerate(out_pages, start=1):
        page_end = offset + len(page_txt)
        if main_end >= page_end or (main_end - offset >= 80):
            last_page = idx
        offset = page_end + 2
    return last_page


def _looks_like_banner_or_venue(text: str) -> bool:
    return bool(
        re.search(
            r"(?i)(?:IEEE|ACM|ISCA|ASPLOS|MICRO|HPCA|ICLR|NeurIPS|ICML|MICCAI|Proceedings|Symposium|Conference|Preprint|arXiv|Under review|Published as)",
            text,
        )
    )


# Copyright and license notices ("Copyright 2025 by the author(s).", "licensed under a Creative Commons ..."),
# as opposed to prose that mentions copyright ("copyrighted books", "Copyright takedown methods").
_COPYRIGHT_NOTICE = (
    r"\bCopyright\s*:?\s*(?:©|\(c\)|\d{4}|held\b|by\b)|\bCopyrights\s+for\b|"
    r"(?:licensed|distributed)\s+under\s+(?:the\s+terms\s+(?:and\s+conditions\s+)?of\s+)?(?:a|the)\s+Creative\s+Commons"
)


def _looks_like_copyright_or_footer(text: str) -> bool:
    # "@" counts only in an email address (not "pass@1"), "IEEE" not in "IEEE 754", and "DOI" only as a word.
    return bool(
        re.search(
            rf"(?i)(?:Permission to make digital|ACM Reference Format|\bISBN\b|\bDOI\b|10\.1145|10\.1109|{_COPYRIGHT_NOTICE}|©|Authorized licensed use|Corresponding author|equal contribution|@[A-Za-z0-9-]+\.[A-Za-z]|\bIEEE\b(?!\s*-?\s*(?:754|802)))",
            text,
        )
    )


def _extract_names_from_preamble(preamble: str, *, title: str = "") -> list[str]:
    """Heuristically extract author names from the stripped title-to-abstract preamble."""
    names: list[str] = []
    title_norm = re.sub(r"\s+", " ", title or "").strip().lower()
    skip_words = {
        "university", "institute", "college", "school", "department", "laboratory",
        "lab", "center", "centre", "research", "corporation", "corp", "inc", "ltd",
        "google", "microsoft", "meta", "nvidia", "intel", "amd", "alibaba", "tencent",
        "huawei", "samsung", "amazon", "apple", "ibm", "china", "usa", "united",
        "states", "kingdom", "japan", "korea", "germany", "france", "canada",
        "switzerland", "beijing", "shanghai", "california", "massachusetts",
        "computer", "science", "engineering", "electrical", "integrated", "circuits",
        "abstract", "keywords", "introduction", "preprint", "anonymous", "authors",
        "speculative", "decoding", "parallel", "architecture", "accelerator", "memory",
        "system", "systems", "network", "networks", "model", "models", "learning",
        "computing", "processing", "hardware", "software", "cache", "hybrid", "bonding",
        "dynamic", "refresh", "thermal", "scaling", "digital", "agent", "swarms",
        "edge", "bandwidth", "efficient", "adaptive", "computation", "proactive",
        "streaming", "inference", "training", "quantization", "transformer", "attention",
    }
    for ln in preamble.splitlines():
        ln = re.sub(r"[∗*†‡§¶0-9,]+", " ", ln).strip()
        if not ln or "@" in ln or "http" in ln.lower() or ":" in ln:
            continue
        words = ln.split()
        if 2 <= len(words) <= 4:
            cand = " ".join(words)
            if title_norm and cand.lower() in title_norm:
                continue
            # Check title-case name heuristic
            if all(w[0].isupper() and w.isalpha() and len(w) >= 2 for w in words):
                if not any(w.lower() in skip_words for w in words):
                    names.append(cand)
    return names


def _strip_preamble_keep_from_abstract(
    text: str, explicit_abstract: str = "", title: str = ""
) -> tuple[str, str, list[str]]:
    """Strip title/author/affiliation preamble and split into (abstract, body, preamble_names)."""
    m = _ABSTRACT_RE.search(text)
    preamble_names: list[str] = []
    if m:
        preamble = text[: m.start()]
        # Skip the first 2 lines (likely title) when extracting author names from preamble
        preamble_lines = [l for l in preamble.splitlines() if l.strip()]
        if len(preamble_lines) > 2:
            preamble_names = _extract_names_from_preamble("\n".join(preamble_lines[1:]), title=title)
        rest = text[m.end() :].strip()
    else:
        # Fallback: drop first 12 lines if they contain emails/affiliations
        lines = text.splitlines()
        cut = 0
        for i, ln in enumerate(lines[:35]):
            if re.search(r"(?i)^\s*(?:#{1,3}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b", ln):
                cut = i
                break
        if cut > 0:
            preamble_names = _extract_names_from_preamble("\n".join(lines[1:cut]), title=title)
            rest = "\n".join(lines[cut:]).strip()
        else:
            rest = text.strip()

    # Split abstract from introduction/body if possible
    intro_m = re.search(
        r"(?im)^(?:#{1,4}\s*|\*{2}\s*)?(?:1\.?\s+|I\.?\s+)?introduction\b.*$",
        rest,
    )
    if intro_m and intro_m.start() < 4500:
        abstract_text = rest[: intro_m.start()].strip()
        body_text = rest[intro_m.start() :].strip()
    elif explicit_abstract:
        abstract_text = explicit_abstract.strip()
        body_text = rest
    else:
        # Take first ~1500 chars or first 2 paragraphs as abstract
        paras = [p.strip() for p in re.split(r"\n\s*\n", rest) if p.strip()]
        if len(paras) >= 2 and len(paras[0]) <= 2500:
            abstract_text = paras[0]
            body_text = "\n\n".join(paras[1:])
        else:
            abstract_text = rest[:1500].strip()
            body_text = rest[1500:].strip()

    return abstract_text, body_text, preamble_names


_TECHNICAL_APPENDIX_HEADER_RE = re.compile(
    r"(?im)^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?"
    r"(?P<header>(?:"
    r"appendix(?:[^\S\r\n]+(?-i:[A-Z0-9]+)(?:\.\d+)*)?(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"supplementary[^\S\r\n]+material(?:[^\S\r\n]*[:.\-–—][^\S\r\n]*[^\r\n]+)?|"
    r"(?-i:[A-Z])(?:\.\d+)?\.?[^\S\r\n]+(?:proofs?|additional|extended|technical|algorithm|ablation|experiment|hyperparameter|detail|setup|preliminar)[^\r\n]{0,80}"
    r"))\r?$"
)

# ACL/EMNLP/NeurIPS appendix headings come out of PyMuPDF as the section number alone on its line and the
# title on the next ("A\nImplementation Details", "B.2\n3D Reconstruction"). _is_letter_line_heading decides
# which matches are headings.
_LETTER_LINE_HEADER_RE = re.compile(
    r"(?m)^[^\S\r\n]*(?P<header>[A-Z](?:\.\d+)*\.?[^\S\r\n]*\r?\n[^\S\r\n]*[A-Z0-9][^\r\n]*?)[^\S\r\n]*\r?$"
)
# A reference entry that a block boundary splits after an author initial ("M.\nZhang (2024). ...") or a leading
# article ("A\nUnified Framework for ...") reads as an entry on its first line, or carries the rest of the entry
# (year, venue, pages) on nearby lines of the same block.
_REFERENCE_ENTRY_MARKER_RE = re.compile(
    r"\b(?:19|20)\d{2}[a-z]?\.(?=\s|$)|\((?:19|20)\d{2}[a-z]?\)|\barXiv\b|\bProceedings\b|\bpp\.\s*\d|\bpages\s+\d"
)
_REFERENCE_ENTRY_TAIL_RE = re.compile(
    r"\.\s+In\s+(?:Proceedings|Advances|Findings|[A-Z][a-z]*[A-Z][A-Za-z]*)\b|\bpages\s+\d+\s*[-–]\s*\d+"
    r"|\bpp\.\s*\d|\barXiv\s+preprint\b|\bCoRR\b|\babs/\d|\b\d+\(\d+\):\d+"
)
# A wrapped list of authors may end just before a publication year, as in "Smith. 2024.".
_REFERENCE_CONTINUATION_RE = re.compile(
    r"(?:^|\.\s+)(?:19|20)\d{2}[a-z]?\.(?=\s|$)"
    r"|^\((?:19|20)\d{2}[a-z]?\)\.?(?=\s|$)"
    r"|^In\s+(?:Proceedings of|Advances in Neural|Findings of)\b"
)
_NEXT_LINE_RE = re.compile(r"\r?\n([^\r\n]*)")
_SECTION_NUMBER_RE = re.compile(
    r"^[^\S\r\n]*(?:(?:#{1,4}|\*{2})[^\S\r\n]*)?(?:(?i:appendix)[^\S\r\n]+)?(?P<num>[A-Z](?:\.\d+)*)\.?(?=\s|:|$)"
)
_CONTAINER_SECTION_PREFIXES = ("artifact appendix", "neurips paper checklist", "paper checklist")

_NON_TECHNICAL_TERMINAL_PREFIXES = (
    "references",
    "bibliography",
    "r e f e r e n c e s",
    "b i b l i o g r a p h y",
    "acknowledg",
    "a c k n o w l e d g",
    "funding",
    "author contribution",
    "competing interest",
    "ethics statement",
    "impact statement",
    "broader impact",
    "reproducibility statement",
    "artifact appendix",
    "neurips paper checklist",
    "paper checklist",
)


def _is_wrapped_appendix_prose_match(text: str, match: re.Match[str]) -> bool:
    """Reject mid-sentence wrapped 'Appendix' prose refs (e.g., 'deferred to\\nAppendix\\nF.', 'in\\nAppendix B.1.', 'Appendix G. For example, ...')."""
    header_raw = match.group("header").strip()
    if not re.match(r"(?i)^appendix\b", header_raw):
        return False
    # Preserve explicit section numbers / markdown headings like "7. Appendix" or "## Appendix A"
    if match.group(0).strip().lower() != header_raw.lower():
        return False
    if header_raw.lstrip().startswith(("#", "*")):
        return False

    before = text[: match.start()].rstrip()
    prev_line = before.splitlines()[-1].strip() if before.splitlines() else ""
    after = text[match.end() :].lstrip()
    next_line = after.splitlines()[0].strip() if after.splitlines() else ""

    prev_incomplete = False
    if prev_line:
        last_char = prev_line[-1]
        raw_last_tok = prev_line.split()[-1]
        clean_last_tok = raw_last_tok.strip("\"'([{*.,;:)]}")
        if (
            last_char in ",;(-–—["
            or prev_line.count("(") > prev_line.count(")")
            or prev_line.count("[") > prev_line.count("]")
        ):
            prev_incomplete = True
        elif last_char not in ".!?:;)]":
            if (clean_last_tok.isalpha() and clean_last_tok.islower()) or raw_last_tok.lower().rstrip(".,;:") in {
                "see", "cf", "vs", "e.g", "i.e", "in", "to", "of", "from", "with", "and", "or", "by", "on", "at", "for", "sec", "app",
            }:
                prev_incomplete = True

    # A real Appendix heading never immediately closes a parenthetical citation or takes a comma/semicolon
    # right after the appendix identifier (e.g., "Appendix C.3). We report...", "Appendix B), where...").
    if re.match(r"(?i)^appendix(?:\s+(?-i:[A-Z0-9]+)(?:\.\d+)*)?\s*[)\],;]", header_raw):
        return True

    if header_raw.lower().rstrip(".:") == "appendix":
        if prev_incomplete:
            return True
        if re.match(r"^[A-Z](?:\.\d+)*(?:[.:](?:\s|$)|$)", next_line) or next_line[:1].islower():
            return True
        return False

    if re.fullmatch(r"(?i)appendix\s+(?-i:[A-Z0-9]+)(?:\.\d+)*[.:]?", header_raw):
        return prev_incomplete or next_line[:1].islower()

    m_id = re.match(r"(?i)^appendix(?:\s+(?-i:[A-Z0-9]+)(?:\.\d+)*)?\s*([.:—–-])\s*(.+)$", header_raw)
    if m_id:
        sep, rest = m_id.group(1), m_id.group(2).strip()
        if prev_incomplete:
            return True
        if sep == ".":
            if rest[:1].islower():
                return True
            if re.match(
                r"(?i)^(?:for\s+(?:example|instance)|however|moreover|furthermore|therefore|thus|similarly|"
                r"specifically|in\s+(?:particular|addition|contrast)|on\s+the\s+other\s+hand|note\s+that|"
                r"here\s+we|this\s+(?:section|appendix|table|figure)\s+(?:shows|presents|gives|provides)|"
                r"we\s+(?:now|also|first|next|present|provide|show|evaluate|defer)|it\s+(?:follows|turns|is)|see\s+also)\b",
                rest,
            ):
                return True
            rest_words = rest.split()
            if rest.endswith(".") and (", " in rest or len(rest_words) >= 9 or bool(re.search(r"\.\s+[A-Z]", rest))):
                return True
    return False


def _section_title(header_text: str) -> str:
    norm = re.sub(r"\s+", " ", header_text.strip().lower()).lstrip("#* ")
    return re.sub(
        r"^(?:appendix(?:\s+[a-z0-9]+(?:\.\d+)*)?|supplementary\s+material|[a-z](?:\.\d+)*|\d+(?:\.\d+)*)\s*(?:[:.\-–—]\s*|\s+)",
        "",
        norm,
    ).strip()


def _is_non_technical_header(header_text: str) -> bool:
    return _section_title(header_text).startswith(_NON_TECHNICAL_TERMINAL_PREFIXES)


def _is_letter_line_heading(text: str, match: re.Match[str]) -> bool:
    """Tell a two-line lettered heading from a lone capital that starts a wrapped line.

    The line above must be blank and the title must contain a word. The title line must not read as a reference
    entry, and nearby lines in the same block must not continue an entry. Allow inline citations in the
    opening paragraph of a technical appendix.
    """
    above = text[: match.start()].split("\n")
    if len(above) >= 2 and above[-2].strip():
        return False
    title = match.group("header").split("\n", 1)[1]
    if not re.search(r"[A-Za-z]{2}", title):
        return False
    if _REFERENCE_ENTRY_MARKER_RE.search(title) or _REFERENCE_ENTRY_TAIL_RE.search(title):
        return False
    # Look for a wrapped author list, title or venue within the same block. Avoid scanning
    # deep into an appendix where ordinary prose may contain bibliographic citations.
    pos = match.end()
    for offset in range(3):
        following = _NEXT_LINE_RE.match(text, pos)
        if not following:
            break
        line = following.group(1).strip()
        if not line:
            break
        if _REFERENCE_CONTINUATION_RE.search(line) or (offset == 0 and _REFERENCE_ENTRY_TAIL_RE.search(line)):
            return False
        pos = following.end()
    return True


def _resolve_lettered_sections(events: list[tuple[int, int, str, str, bool]]) -> list[tuple[int, int, str, str]]:
    """Place lettered headings in the sections that contain them.

    A heading numbered under a dropped section is dropped with it at any depth (D.1 and D.1.2 under "D Broader
    Impacts", A.2.1 under "A.2 Broader Impact"). An unnumbered Artifact Appendix or Paper Checklist holds the
    lettered headings after it as its own subsections until the lettering restarts at A, which opens an appendix
    placed after it; an artifact appendix's own "A Abstract" stays inside. A numbered "D Artifact Appendix" is a
    dropped section like any other, so "E" after it opens normally.
    """
    resolved: list[tuple[int, int, str, str]] = []
    in_container = False
    dropped_num: str | None = None
    for start, end, kind, hdr, lettered in events:
        num_match = _SECTION_NUMBER_RE.match(hdr)
        num = num_match.group("num") if num_match else ""
        if lettered and in_container and (num != "A" or _section_title(hdr).startswith("abstract")):
            continue
        in_container = False
        if dropped_num and num.startswith(dropped_num + "."):
            kind = "drop"
        else:
            dropped_num = num if num and kind == "drop" else None
        if kind == "drop" and not num and _section_title(hdr).startswith(_CONTAINER_SECTION_PREFIXES):
            in_container = True
        resolved.append((start, end, kind, hdr))
    return resolved


def _is_terminal_heading(text: str, match: re.Match[str]) -> bool:
    """Tell a real terminal section header from a wrapped sentence that ends on a line of its own.

    Section headers start with a capital letter, so a lowercase "appendix." alone on a line is body text.
    A header ending in "." or ":" directly below a line that stops mid-sentence (ends in a lowercase letter
    or a comma) is body text too, as in "deferred to the\\nAppendix.". Real headers start their own line group.
    """
    header = match.group("header")
    if header[:1].islower():
        return False
    if not header.rstrip().endswith((".", ":")):
        return True
    before = text[: match.start()].splitlines()
    prev_end = before[-1].rstrip()[-1:] if before else ""
    return not (prev_end.islower() or prev_end == ",")


# Cap fractional cutoffs so huge appendices do not push them past Acknowledgments/References.
_MAX_TERMINAL_MIN_POS = 8000
_MAX_INLINE_TERMINAL_MIN_POS = 12000


def _terminal_section_min_positions(text_len: int) -> tuple[int, int]:
    return (
        min(int(0.20 * text_len), _MAX_TERMINAL_MIN_POS),
        min(int(0.35 * text_len), _MAX_INLINE_TERMINAL_MIN_POS),
    )


def _strip_terminal_sections(text: str) -> str:
    """Truncate text at Acknowledgments / References / Appendix / Funding."""
    min_pos, inline_min_pos = _terminal_section_min_positions(len(text))
    earliest = len(text)
    for match in _TERMINAL_SECTION_RE.finditer(text):
        if not _is_terminal_heading(text, match):
            continue
        if _is_wrapped_appendix_prose_match(text, match):
            continue
        if match.start("header") >= min_pos:
            earliest = match.start()
            break
    for match in _INLINE_TERMINAL_SECTION_RE.finditer(text):
        if match.start() >= inline_min_pos:
            earliest = min(earliest, match.start())
            break
    return text[:earliest].strip()


def split_body_and_technical_appendix(text: str) -> tuple[str, str, dict[str, Any]]:
    """Split manuscript into main body and sanitized-ready technical appendix sections.

    Drops non-technical terminal sections (References, Bibliography, Acknowledgments, Funding,
    Author Contributions, Competing Interests, Ethics Statement, Broader Impact, Artifact Appendix)
    while preserving Appendix proofs, derivations, ablations, and experimental specifications.
    """
    min_pos, inline_min_pos = _terminal_section_min_positions(len(text))

    anchor_events: list[tuple[int, int, str, str, bool]] = []
    bare_lettered_events: list[tuple[int, int, str, str, bool]] = []
    guard_triggered = False
    for m in _TERMINAL_SECTION_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if not _is_terminal_heading(text, m):
            continue
        if m.start("header") >= min_pos:
            kind = "drop" if _is_non_technical_header(hdr) else "appendix"
            anchor_events.append((m.start(), m.end(), kind, hdr, False))

    for m in _INLINE_TERMINAL_SECTION_RE.finditer(text):
        if m.start() >= inline_min_pos:
            anchor_events.append((m.start(), m.end(), "drop", m.group(0), False))

    for m in _TECHNICAL_APPENDIX_HEADER_RE.finditer(text):
        hdr = m.group("header")
        if _is_wrapped_appendix_prose_match(text, m):
            guard_triggered = True
            continue
        if m.start() >= min_pos:
            kind = "drop" if _is_non_technical_header(hdr) else "appendix"
            if re.match(r"(?i)^(?:appendix|supplementary\b)", hdr.strip()):
                anchor_events.append((m.start(), m.end(), kind, hdr, False))
            else:
                bare_lettered_events.append((m.start(), m.end(), kind, hdr, True))

    for m in _LETTER_LINE_HEADER_RE.finditer(text):
        if m.start() >= min_pos and _is_letter_line_heading(text, m):
            hdr = m.group("header")
            kind = "drop" if _is_non_technical_header(hdr) else "appendix"
            bare_lettered_events.append((m.start(), m.end(), kind, hdr, True))

    # Bare lettered headings (e.g., "A. Experimental Setup") BEFORE References / Appendix are IEEE/ACM
    # main-body subsections; only accept them AFTER at least one terminal/explicit-appendix anchor.
    events = list(anchor_events)
    if anchor_events and bare_lettered_events:
        earliest_anchor = min(ev[0] for ev in anchor_events)
        events.extend(ev for ev in bare_lettered_events if ev[0] > earliest_anchor)

    if not events:
        return text.strip(), "", {"appendix_available": False, "mid_sentence_guard_triggered": guard_triggered}

    events.sort(key=lambda e: (e[0], 0 if e[2] == "drop" else 1))
    deduped: list[tuple[int, int, str, str, bool]] = []
    for ev in events:
        if deduped and abs(ev[0] - deduped[-1][0]) <= 12:
            if deduped[-1][2] == "appendix" and ev[2] == "drop":
                deduped[-1] = ev
            continue
        deduped.append(ev)
    dedup = _resolve_lettered_sections(deduped)

    first_cut = dedup[0][0]
    main_body = text[:first_cut].strip()

    appendix_chunks: list[str] = []
    for idx, (start, _end, kind, _hdr) in enumerate(dedup):
        seg_end = dedup[idx + 1][0] if idx + 1 < len(dedup) else len(text)
        if kind == "appendix":
            seg = text[start:seg_end].strip()
            if seg:
                appendix_chunks.append(seg)

    tech_app = "\n\n".join(appendix_chunks).strip()
    return main_body, tech_app, {
        "appendix_available": bool(tech_app),
        "mid_sentence_guard_triggered": guard_triggered,
    }


def _truncate_body_head_tail(clean_text: str, budget: int, *, head_ratio: float = 0.80) -> tuple[str, bool]:
    """Uniform head+tail truncation preserving sentence/paragraph boundaries."""
    if len(clean_text) <= budget:
        return clean_text, False
    omission_marker = (
        "\n\n[... middle section omitted due to uniform cohort character budget; "
        "record omitted material as unobservable rather than nonexistent ...]\n\n"
    )
    avail = max(400, budget - len(omission_marker))
    head_budget = int(head_ratio * avail)
    tail_budget = avail - head_budget

    head_raw = clean_text[:head_budget]
    last_para = head_raw.rfind("\n\n")
    last_sent = head_raw.rfind(". ")
    if last_para > int(0.80 * head_budget):
        head_part = head_raw[:last_para].strip()
    elif last_sent > int(0.80 * head_budget):
        head_part = head_raw[: last_sent + 1].strip()
    else:
        head_part = head_raw.strip()

    tail_raw = clean_text[-tail_budget:] if tail_budget > 0 else ""
    first_para = tail_raw.find("\n\n")
    if 0 < first_para < int(0.25 * max(tail_budget, 1)):
        tail_part = tail_raw[first_para + 2 :].strip()
    else:
        tail_part = tail_raw.strip()

    combined = f"{head_part}{omission_marker}{tail_part}".strip() if tail_part else f"{head_part}{omission_marker}".strip()
    return combined, True


def _sanitize_text_block(
    text: str,
    *,
    known_authors: list[str] | None = None,
    title_to_scrub: str | None = None,
) -> str:
    """Apply aggressive multi-pass sanitization to remove all identifying/venue/award cues."""
    # Pass 1: Protect technical standards before stripping publisher acronyms
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", "FP-754", text)
    text = re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", "STD-802", text)

    # Pass 2: Drop entire lines matching copyright / proceedings / award / arXiv banners
    cleaned_lines: list[str] = []
    skip_acm_ref_block = False
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"(?i)^(?:ACM\s+Reference\s+Format|CCS\s+Concepts)\s*:?", s):
            skip_acm_ref_block = True
            continue
        if skip_acm_ref_block:
            if not s or re.match(r"(?i)^(?:#{1,3}\s*|\d+\.?\s+|[IVX]+\.?\s+)?(?:1\s+)?Introduction\b", s):
                skip_acm_ref_block = False
            else:
                # End block after short copyright/citation lines
                if len(s) > 220 and not _looks_like_copyright_or_footer(s):
                    skip_acm_ref_block = False
                else:
                    continue

        if any(p.match(s) for p in _LINE_DROP_PATTERNS):
            continue
        # Drop lines that are predominantly emails or copyright notices
        if _looks_like_copyright_or_footer(s) and len(s) < 260:
            if re.search(
                rf"(?i)(?:Permission to make|ACM ISBN|10\.1145|10\.1109|Authorized licensed|{_COPYRIGHT_NOTICE}|©|Reference Format|Corresponding author)",
                s,
            ):
                continue
        cleaned_lines.append(ln)

    text = "\n".join(cleaned_lines)

    # Pass 3: Inline redactions (URLs including line-wrapped URLs, emails, arXiv IDs, DOIs, copyright snippets, awards, venues)
    text = _WRAPPED_URL_RE.sub("[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:https?://\S+|www\.\S+)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?i)(?:(?:github|gitlab|huggingface)\.(?:com|co)/\S+|[\w.-]+\.github\.io\b\S*)", "[ANONYMIZED_URL]", text)
    text = re.sub(r"(?:\{[^{}\n]*\}|[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[ANONYMIZED_EMAIL]", text)
    text = re.sub(r"(?i)\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", "[PREPRINT_ID]", text)
    text = re.sub(r"(?i)\bdoi\s*[:/]?\s*10\.\d{4,9}/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"10\.(?:1145|1109)/\s*\S*", "[DOI_REDACTED]", text)
    text = re.sub(r"(?i)97[89]-[0-9]-[0-9]{3,5}-[0-9]{3,5}(?:-[0-9X])?", "[ISBN_REDACTED]", text)
    text = re.sub(r"(?i)©\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)copyright\s*(?:©|\(c\))?\s*\d{4}[^\n]*", "", text)
    text = re.sub(r"(?i)permission\s+to\s+make\s+digital\s+or\s+hard\s+copies[^\n]*", "", text)
    text = re.sub(r"(?i)authorized\s+licensed\s+use\s+limited\s+to[^\n]*", "", text)
    text = re.sub(r"(?i)acm\s+reference\s+format[^\n]*", "", text)
    # Catch copyright patterns that survive Pass 2 line-length caps or wrapped line breaks.
    text = AUDIT_PATTERNS["publisher_copyright"].sub("[COPYRIGHT_REDACTED]", text)

    # Redact award & decision markers
    text = AUDIT_PATTERNS["award_or_decision"].sub("[REDACTED]", text)
    text = AUDIT_PATTERNS["venue_banner"].sub("[VENUE]", text)
    text = AUDIT_PATTERNS["venue_acronym"].sub("[VENUE]", text)

    # Pass 4: Scrub known author names (full names >= 5 chars, avoiding tiny 2-letter tokens)
    if known_authors:
        # Sort longest first so full names are scrubbed cleanly
        uniq_authors = sorted(
            {a.strip() for a in known_authors if a and len(a.strip()) >= 5},
            key=len,
            reverse=True,
        )
        for author in uniq_authors:
            pat = _author_pattern(author)
            if pat is not None:
                text = pat.sub("[AUTHOR]", text)

    # Pass 5: Optionally scrub exact verbatim paper title if requested (prevents title-lookup memorization)
    if title_to_scrub and len(title_to_scrub.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", title_to_scrub.strip())
        # Scrub full title and subtitle if long enough
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        text = t_pat.sub("[MANUSCRIPT_TITLE]", text)

    # Pass 6: Strip control/null characters and normalize excessive whitespace
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def audit_blinding(
    blind_text: str,
    *,
    known_authors: list[str] | None = None,
    forbidden_title: str | None = None,
) -> tuple[bool, list[str]]:
    """Programmatically verify zero leakage of venue, author, copyright, award, or URL cues.

    Returns:
        (passed: bool, findings: list[str])
    """
    findings: list[str] = []
    for name, pat in AUDIT_PATTERNS.items():
        m = pat.search(blind_text)
        if m:
            snippet = blind_text[max(0, m.start() - 25) : min(len(blind_text), m.end() + 25)]
            findings.append(f"{name}: matched {m.group(0)!r} in {snippet!r}")

    if known_authors:
        for author in known_authors:
            author = author.strip()
            if len(author) >= 6:
                pat = _author_pattern(author)
                if pat is not None:
                    m = pat.search(blind_text)
                    if m:
                        findings.append(f"author_leak: matched {m.group(0)!r}")

    if forbidden_title and len(forbidden_title.strip()) >= 15:
        t_clean = re.sub(r"\s+", " ", forbidden_title.strip())
        t_pat = re.compile(re.escape(t_clean).replace(r"\ ", r"\s+"), flags=re.IGNORECASE)
        if t_pat.search(blind_text):
            findings.append(f"title_leak: verbatim title found ({t_clean[:50]!r})")

    return (len(findings) == 0), findings


def blind_paper(
    paper: RawPaper,
    anon_id: str,
    *,
    max_body_chars: int = 16000,
    max_abstract_chars: int = 2400,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = False,
) -> BlindedPaper:
    """Convert a RawPaper into a uniformly formatted, length-equalized BlindedPaper."""
    raw_text = paper.raw_text
    known_authors = list(paper.authors)

    # Extract abstract & body, stripping preamble
    abstract_text, body_text, preamble_names = _strip_preamble_keep_from_abstract(
        raw_text, explicit_abstract=paper.abstract, title=paper.title
    )
    known_authors.extend(preamble_names)

    title_to_scrub = None if include_title else paper.title
    clean_abstract = _sanitize_text_block(
        abstract_text, known_authors=known_authors, title_to_scrub=title_to_scrub
    )[:max_abstract_chars].strip()

    visibility: dict[str, Any]
    if preserve_technical_appendix:
        main_raw, app_raw, split_meta = split_body_and_technical_appendix(body_text)
        clean_main = _sanitize_text_block(
            main_raw, known_authors=known_authors, title_to_scrub=title_to_scrub
        )
        clean_app = (
            _sanitize_text_block(app_raw, known_authors=known_authors, title_to_scrub=title_to_scrub)
            if app_raw
            else ""
        )
        app_available = bool(clean_app)
        # Main-Body-First priority: never truncate the main body just to reserve space for appendices.
        main_budget = max_body_chars

        clean_body, body_truncated = _truncate_body_head_tail(clean_main, main_budget)
        remaining_budget = max(0, max_body_chars - len(clean_body))
        app_part = ""
        app_truncated = False
        if app_available and remaining_budget >= 400:
            app_part, app_truncated = _truncate_body_head_tail(clean_app, remaining_budget, head_ratio=0.85)

        visibility = {
            "body_truncated": body_truncated,
            "appendix_available": app_available,
            "appendix_included": bool(app_part),
            "appendix_truncated": app_truncated,
            "body_chars_raw": len(clean_main),
            "body_chars_kept": len(clean_body),
            "appendix_chars_raw": len(clean_app),
            "appendix_chars_kept": len(app_part),
            "mid_sentence_guard_triggered": bool(split_meta.get("mid_sentence_guard_triggered", False)),
        }
    else:
        body_text = _strip_terminal_sections(body_text)
        clean_main = _sanitize_text_block(
            body_text, known_authors=known_authors, title_to_scrub=title_to_scrub
        )
        clean_body, body_truncated = _truncate_body_head_tail(clean_main, max_body_chars)
        app_part = ""
        visibility = {
            "body_truncated": body_truncated,
            "appendix_available": False,
            "appendix_included": False,
            "appendix_truncated": False,
            "body_chars_raw": len(clean_main),
            "body_chars_kept": len(clean_body),
            "appendix_chars_raw": 0,
            "appendix_chars_kept": 0,
            "mid_sentence_guard_triggered": False,
        }

    sections = [f"# [{anon_id}]"]
    if include_title and paper.title:
        clean_title = _sanitize_text_block(paper.title, known_authors=known_authors)
        sections.append(f"## Title\n{clean_title}")
    sections.append(f"## Abstract\n{clean_abstract}")
    sections.append(f"## Main Body\n{clean_body}")
    if app_part:
        sections.append(f"## Technical Appendix (Sanitized Proofs & Extended Results)\n{app_part}")

    blind_text = "\n\n".join(sections)

    passed, findings = audit_blinding(
        blind_text,
        known_authors=known_authors,
        forbidden_title=title_to_scrub,
    )
    if strict and not passed:
        raise ValueError(
            f"Blinding audit FAILED for {paper.paper_id} ({anon_id}): {findings[:5]}"
        )

    return BlindedPaper(
        anon_id=anon_id,
        blind_text=blind_text,
        char_count=len(blind_text),
        audit_passed=passed,
        audit_findings=findings,
        visibility=visibility,
    )


def blind_pdf_file(
    pdf_path: str | Path,
    *,
    paper_id: str | None = None,
    title: str = "",
    authors: list[str] | None = None,
    venue: str = "",
    year: int | None = None,
    label: str = "",
) -> RawPaper:
    """Load a PDF file via geometry-aware extraction into a RawPaper ready for blinding."""
    p = Path(pdf_path)
    out_pages, meta_authors, meta_title = _extract_cleaned_pages(p)
    raw_text = re.sub(
        r"([A-Za-z])-\n([a-z])", r"\1\2", "\n\n".join(page for page in out_pages if page)
    )
    stripped_len = len(raw_text.strip())
    # Scope the <200-char floor to multi-page PDFs so 1-page title-only drafts still load.
    if stripped_len == 0 or (len(out_pages) >= 2 and stripped_len < 200):
        raise ValueError(
            f"PDF contains insufficient extractable text ({stripped_len} chars across "
            f"{len(out_pages)} page(s)); it appears scanned or image-only: {p}"
        )
    main_body_pages = count_main_body_pages_from_pages(out_pages)
    all_authors = list(authors or []) + meta_authors
    return RawPaper(
        paper_id=paper_id or p.stem,
        title=title or meta_title,
        raw_text=raw_text,
        authors=all_authors,
        source_path=str(p),
        venue=venue,
        year=year,
        label=label,
        metadata={"main_body_pages": main_body_pages},
    )


def create_sealed_pool(
    candidate: RawPaper | None,
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    include_title: bool = False,
    strict: bool = True,
    preserve_technical_appendix: bool = True,
) -> SealedPool:
    """Cryptographically shuffle candidate + reference papers and seal the identity map."""
    items: list[tuple[bool, RawPaper]] = [(False, r) for r in references]
    if candidate is not None:
        items.append((True, candidate))

    rng = secrets.SystemRandom()
    rng.shuffle(items)

    blinded_papers: list[BlindedPaper] = []
    key_map: dict[str, dict[str, Any]] = {}
    candidate_anon_id: str | None = None

    for idx, (is_cand, raw) in enumerate(items, start=1):
        anon_id = f"Paper_{idx:02d}"
        bp = blind_paper(
            raw,
            anon_id,
            max_body_chars=max_body_chars,
            include_title=include_title,
            strict=strict,
            preserve_technical_appendix=preserve_technical_appendix,
        )
        blinded_papers.append(bp)
        key_map[anon_id] = {
            "paper_id": raw.paper_id,
            "is_candidate": is_cand,
            "title": raw.title,
            "venue": raw.venue,
            "year": raw.year,
            "label": raw.label,
            "source_path": raw.source_path,
            "char_count": bp.char_count,
            "audit_passed": bp.audit_passed,
        }
        if is_cand:
            candidate_anon_id = anon_id

    return SealedPool(
        papers=blinded_papers,
        key_map=key_map,
        candidate_anon_id=candidate_anon_id,
    )


def _author_pattern(author: str) -> re.Pattern[str] | None:
    """Compile a flexible word-bounded regex for a multi-token author name (supports dotted suffixes)."""
    parts = [re.escape(p) for p in author.split() if len(p) >= 2]
    if len(parts) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", flags=re.IGNORECASE)


_PAGE0_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*1\s*(?:[:.\-–—]|$)", re.I)
_ANY_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?|Table)\s*\d+\s*(?:[:.\-–—]|$)", re.I)
_INTRO_OR_ABSTRACT_RE = re.compile(r"^(?:#{1,4}\s*)?(?:abstract\b|1\.?\s+introduction\b|I\.?\s+introduction\b)", re.I)
_BADGE_SHORT_TEXT_RE = re.compile(r"(?i)\b(?:results?\s+(?:reproduced|replicated)|acm|ieee|usenix)\b")
_PREAMBLE_AUTHOR_HINT_RE = re.compile(
    r"(?i)(?:@|university|institute|college|department|school|laboratory|lab\b|research|"
    r"google|microsoft|meta|nvidia|intel|amd|amazon|apple|ibm|equal\s+contribution|"
    r"correspond(?:ing|ence)|https?://|github\.com)"
)


@dataclass
class _Page0Context:
    page: pymupdf.Page
    w_pt: float
    h_pt: float
    text_blocks: list[tuple[pymupdf.Rect, str]]
    figure_prims: list[pymupdf.Rect]
    table_prims: list[pymupdf.Rect]
    copyright_rects: list[pymupdf.Rect]
    forbidden_rects: list[pymupdf.Rect]
    caption_blocks: list[tuple[pymupdf.Rect, str]]
    abstract_y0: float | None
    author_end_y1: float | None


def _page_text_blocks(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    return [
        (pymupdf.Rect(float(b[0]), float(b[1]), float(b[2]), float(b[3])), str(b[4]).strip())
        for b in (page.get_text("blocks") or [])
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]


def _extract_pdf_known_authors(
    doc: pymupdf.Document,
    p0_blocks: list[tuple[pymupdf.Rect, str]],
    first_visual_y0: float | None,
) -> list[str]:
    """Collect deduplicated author names from PDF metadata and Page 0 pre-figure preamble."""
    meta_title, names = _detect_pdf_title_and_authors(doc)
    abs_y0 = min((r.y0 for r, txt in p0_blocks if re.match(r"^(?:#{1,4}\s*)?abstract\b", txt, re.I)), default=None)
    if abs_y0 is not None:
        cutoff_y = min(abs_y0, first_visual_y0) if first_visual_y0 is not None else abs_y0
        preamble_lines = [
            ln.strip()
            for r, txt in sorted(p0_blocks, key=lambda item: (item[0].y0, item[0].x0))
            if r.y1 <= cutoff_y + 4.0
            for ln in txt.splitlines()
            if ln.strip()
        ]
        if len(preamble_lines) > 1:
            names.extend(_extract_names_from_preamble("\n".join(preamble_lines[1:]), title=meta_title))

    deduped: list[str] = []
    seen: set[str] = set()
    for n in names:
        norm = " ".join(n.split())
        if len(norm) >= 5 and norm.lower() not in seen:
            seen.add(norm.lower())
            deduped.append(norm)
    return deduped


def _mask_pdf_rects_on_image(
    draw: Any,
    rects: list[pymupdf.Rect],
    clip_rect: pymupdf.Rect,
    img_size: tuple[int, int],
) -> None:
    """Paint white boxes over PDF-space rects mapped into a clipped image."""
    img_w, img_h = img_size
    sx = float(img_w) / max(float(clip_rect.width), 1.0)
    sy = float(img_h) / max(float(clip_rect.height), 1.0)
    for r in rects:
        inter = pymupdf.Rect(r) & clip_rect
        if inter.is_empty:
            continue
        x0 = max(0, int((inter.x0 - clip_rect.x0) * sx) - 2)
        y0 = max(0, int((inter.y0 - clip_rect.y0) * sy) - 2)
        x1 = min(img_w, int((inter.x1 - clip_rect.x0) * sx) + 2)
        y1 = min(img_h, int((inter.y1 - clip_rect.y0) * sy) + 2)
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1, y1], fill="white")


def _mask_technical_standards(txt: str) -> str:
    txt = re.sub(r"(?i)\bIEEE\s*[- ]?\s*754\b", lambda m: "F" * len(m.group(0)), txt)
    return re.sub(r"(?i)\bIEEE\s*[- ]?\s*802\.\d+[a-z]*\b", lambda m: "S" * len(m.group(0)), txt)


def _collect_sensitive_text_rects(
    page: pymupdf.Page,
    clip_rect: pymupdf.Rect,
    *,
    author_pats: list[re.Pattern[str]],
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Return (all_sensitive_text_rects, badge_specific_text_rects) inside `clip_rect`."""
    lines_by_key: dict[tuple[int, int], list[tuple[pymupdf.Rect, str]]] = {}
    for w in page.get_text("words", clip=clip_rect) or []:
        if len(w) >= 8:
            lines_by_key.setdefault((int(w[5]), int(w[6])), []).append(
                (pymupdf.Rect(float(w[0]), float(w[1]), float(w[2]), float(w[3])), str(w[4]))
            )

    blocks_by_id: dict[int, list[list[tuple[pymupdf.Rect, str]]]] = {}
    for (bno, _), wlist in sorted(lines_by_key.items()):
        blocks_by_id.setdefault(bno, []).append(wlist)

    redact_rects: list[pymupdf.Rect] = []
    badge_rects: list[pymupdf.Rect] = []
    scan_pats = [*AUDIT_PATTERNS.values(), *author_pats]
    award_pat = AUDIT_PATTERNS["award_or_decision"]

    def _scan_indexed(text: str, entries: list[tuple[int, int, pymupdf.Rect]], patterns: list[re.Pattern[str]]) -> None:
        masked = _mask_technical_standards(text)
        for pat in patterns:
            for m in pat.finditer(masked):
                matched = [r for ws, we, r in entries if we > m.start() and ws < m.end()]
                redact_rects.extend(matched)
                if pat is award_pat:
                    badge_rects.extend(matched)

    for line_items in blocks_by_id.values():
        block_entries: list[tuple[int, int, pymupdf.Rect]] = []
        block_parts: list[str] = []
        cursor = 0
        for wlist in line_items:
            line_entries: list[tuple[int, int, pymupdf.Rect]] = []
            line_parts: list[str] = []
            lcur = 0
            line_union = pymupdf.Rect()
            for idx, (wr, wt) in enumerate(wlist):
                if idx > 0:
                    line_parts.append(" ")
                    lcur += 1
                    cursor += 1
                line_parts.append(wt)
                line_entries.append((lcur, lcur + len(wt), wr))
                block_entries.append((cursor, cursor + len(wt), wr))
                line_union |= wr
                lcur += len(wt)
                cursor += len(wt)

            line_txt = "".join(line_parts)
            line_chk = _mask_technical_standards(line_txt).strip()
            if any(p.match(line_chk) for p in _VISUAL_LINE_DROP_PATTERNS):
                redact_rects.append(line_union)
                if award_pat.search(line_txt) or _BADGE_SHORT_TEXT_RE.search(line_txt):
                    badge_rects.append(line_union)
            else:
                _scan_indexed(line_txt, line_entries, scan_pats)
                if len(line_chk) <= 60 and _BADGE_SHORT_TEXT_RE.search(line_chk):
                    badge_rects.append(line_union)

            block_parts.extend((line_txt, "\n"))
            cursor += 1

        if len(line_items) > 1:
            _scan_indexed("".join(block_parts), block_entries, [*scan_pats, _WRAPPED_URL_RE])

    return redact_rects, badge_rects


def _find_interior_badge_rects(
    page: pymupdf.Page,
    badge_text_rects: list[pymupdf.Rect],
    blocked_digests: set[bytes],
) -> list[pymupdf.Rect]:
    """Identify graphical/vector badges on interior pages while preserving real figures."""
    w_pt = float(page.rect.width) or 612.0
    h_pt = float(page.rect.height) or 792.0
    caption_rects = [r for r, txt in _page_text_blocks(page) if _ANY_CAPTION_RE.match(txt)]

    visual_cands: list[tuple[pymupdf.Rect, bytes | None]] = [
        (pymupdf.Rect(im["bbox"]), im.get("digest"))
        for im in (page.get_image_info(hashes=True) or [])
        if pymupdf.Rect(im["bbox"]).width >= 10 and pymupdf.Rect(im["bbox"]).height >= 10
    ] + [
        (pymupdf.Rect(dr), None)
        for dr in (page.cluster_drawings(x_tolerance=6, y_tolerance=6) or [])
        if pymupdf.Rect(dr).width >= 12 and pymupdf.Rect(dr).height >= 12
    ]

    to_mask: list[pymupdf.Rect] = []
    for r, digest in visual_cands:
        is_badge_sized = r.width <= 0.35 * w_pt and r.height <= 0.30 * h_pt
        if digest and is_badge_sized and digest in blocked_digests:
            to_mask.append(r)
            continue
        if is_badge_sized and any((r + (-36, -36, 36, 36)).intersects(br) for br in badge_text_rects):
            to_mask.append(r)
            continue
        is_small_icon = (
            r.width <= 0.22 * w_pt and r.height <= 0.16 * h_pt and (r.width * r.height) <= 0.025 * w_pt * h_pt
        )
        in_extended_edge = r.y1 < 0.16 * h_pt or r.y0 > 0.84 * h_pt or r.x1 < 0.12 * w_pt or r.x0 > 0.88 * w_pt
        if is_small_icon and in_extended_edge:
            in_tight_top_bottom = r.y1 < 0.13 * h_pt or r.y0 > 0.87 * h_pt
            near_caption = (not in_tight_top_bottom) and any((c + (-24, -90, 24, 50)).intersects(r) for c in caption_rects)
            near_large_fig = any(
                (other is not r)
                and (other.width >= 0.25 * w_pt or other.height >= 0.18 * h_pt)
                and (other + (-24, -24, 24, 24)).intersects(r)
                for other, _ in visual_cands
            )
            if not near_caption and not near_large_fig:
                to_mask.append(r)
    return to_mask


def _collect_page0_visuals(
    page: pymupdf.Page,
    w_pt: float,
    h_pt: float,
) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Collect valid figure and table visual primitives on Page 0 outside header/footer bands."""
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt

    def _valid(r: pymupdf.Rect, *, allow_thin_cluster: bool = False) -> bool:
        if r.width < 18 or r.height < 12 or r.y1 <= top_banner_y or r.y0 >= footer_y:
            return False
        if not allow_thin_cluster and (r.width / max(r.height, 1.0) > 25.0 and r.height < 18):
            return False
        return not (r.width > 0.82 * w_pt and r.height > 0.72 * h_pt)

    fig_prims = [
        r
        for r in (
            [pymupdf.Rect(im["bbox"]) for im in (page.get_image_info(xrefs=False) or [])]
            + [pymupdf.Rect(dr) for dr in (page.cluster_drawings(x_tolerance=10, y_tolerance=10) or [])]
        )
        if _valid(r)
    ]
    tbl_prims = [
        pymupdf.Rect(dr)
        for dr in (page.cluster_drawings(x_tolerance=12, y_tolerance=42, final_filter=False) or [])
        if _valid(pymupdf.Rect(dr), allow_thin_cluster=True)
    ]
    return fig_prims, tbl_prims


def _merge_rect_cluster(
    seeds: list[pymupdf.Rect],
    candidates: list[pymupdf.Rect],
    *,
    gap_x: float = 24.0,
    gap_y: float = 28.0,
) -> tuple[list[pymupdf.Rect], pymupdf.Rect]:
    """Transitively expand `seeds` with nearby `candidates` and return (members, union_rect)."""
    linked = list(seeds)
    union = pymupdf.Rect(seeds[0])
    for s in seeds[1:]:
        union |= s
    changed = True
    while changed:
        changed = False
        for c in candidates:
            if c not in linked and (union + (-gap_x, -gap_y, gap_x, gap_y)).intersects(c):
                linked.append(c)
                union |= c
                changed = True
    return linked, union


def _crop_passes_page0_guardrails(
    ctx: _Page0Context,
    crop: pymupdf.Rect,
    allowed_caption: pymupdf.Rect | None,
    linked_visuals: list[pymupdf.Rect],
) -> bool:
    """Enforce fail-closed Page 0 figure crop boundaries."""
    if crop.width < 0.22 * ctx.w_pt or crop.height < 0.08 * ctx.h_pt or (crop.width * crop.height) < 0.02 * ctx.w_pt * ctx.h_pt:
        return False
    if crop.width > 0.94 * ctx.w_pt and crop.height > 0.72 * ctx.h_pt:
        return False
    if crop.y0 < 0.08 * ctx.h_pt or crop.y1 > 0.90 * ctx.h_pt:
        return False
    if crop.y1 > 0.65 * ctx.h_pt:
        for cr in ctx.copyright_rects:
            if (cr + (-24, -24, 24, 24)).intersects(crop):
                return False
            if crop.y1 > 0.78 * ctx.h_pt and min(crop.x1, cr.x1) > max(crop.x0, cr.x0) - 20:
                return False
    if any((fr + (-4, -4, 4, 4)).intersects(crop) for fr in ctx.forbidden_rects):
        return False

    for br, btxt in ctx.text_blocks:
        if allowed_caption is not None and br == allowed_caption:
            continue
        br_in = br & ctx.page.rect
        inside_visual = (
            len(btxt) < 120
            and not _INTRO_OR_ABSTRACT_RE.match(btxt)
            and any(
                not (vr & br_in).is_empty and ((vr & br_in).get_area() / max(br_in.get_area(), 1.0)) >= 0.60
                for vr in linked_visuals
            )
        )
        if inside_visual:
            continue
        inter = br & crop
        if not inter.is_empty and inter.width >= 40.0 and inter.height >= 6.0 and (len(btxt) >= 120 or _INTRO_OR_ABSTRACT_RE.match(btxt)):
            return False
    return True


def _build_page0_context(
    page: pymupdf.Page,
    author_pats: list[re.Pattern[str]],
    text_blocks: list[tuple[pymupdf.Rect, str]],
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]],
) -> _Page0Context:
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    fig_prims, tbl_prims = visuals
    top_banner_y, footer_y = 0.08 * h_pt, 0.90 * h_pt
    substantial = [r for r in (fig_prims + tbl_prims) if r.width >= 0.20 * w_pt and r.height >= 0.07 * h_pt]

    copyright_rects = [
        r
        for r, txt in text_blocks
        if (r.y0 > 0.65 * h_pt and (_looks_like_copyright_or_footer(txt) or _looks_like_banner_or_venue(txt)))
        or (r.y0 > 0.78 * h_pt and bool(_PREAMBLE_AUTHOR_HINT_RE.search(txt)))
    ]
    abstract_y0 = min(
        (r.y0 for r, txt in text_blocks if r.y0 >= top_banner_y and _INTRO_OR_ABSTRACT_RE.match(txt)),
        default=None,
    )
    caption_blocks = [
        (r, txt)
        for r, txt in text_blocks
        if top_banner_y <= r.y0 and r.y1 <= footer_y and _PAGE0_CAPTION_RE.match(txt)
        and not (r.y0 > 0.65 * h_pt and _looks_like_copyright_or_footer(txt))
    ]
    caption_set = {id(r) for r, _ in caption_blocks}

    preamble_limit = abstract_y0 if abstract_y0 is not None else 0.40 * h_pt
    first_visual_y0 = min((r.y0 for r in substantial), default=preamble_limit)
    forbidden_rects = [r for r, _ in text_blocks if r.y1 <= top_banner_y or r.y0 >= footer_y] + copyright_rects
    author_end_y1: float | None = None
    for r, txt in sorted(text_blocks, key=lambda item: (item[0].y0, item[0].x0)):
        if r.y0 >= preamble_limit or id(r) in caption_set:
            continue
        if any((vp + (-8, -8, 8, 8)).intersects(r) for vp in substantial):
            continue
        if r.y1 <= first_visual_y0 + 4.0 or _PREAMBLE_AUTHOR_HINT_RE.search(txt) or any(p.search(txt) for p in author_pats):
            forbidden_rects.append(r)
            author_end_y1 = r.y1 if author_end_y1 is None else max(author_end_y1, r.y1)

    return _Page0Context(
        page=page, w_pt=w_pt, h_pt=h_pt, text_blocks=text_blocks,
        figure_prims=fig_prims, table_prims=tbl_prims,
        copyright_rects=copyright_rects, forbidden_rects=forbidden_rects,
        caption_blocks=caption_blocks, abstract_y0=abstract_y0, author_end_y1=author_end_y1,
    )


def _render_verified_page0_crop(
    ctx: _Page0Context,
    union_r: pymupdf.Rect,
    cap_r: pymupdf.Rect | None,
    linked: list[pymupdf.Rect],
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    from PIL import Image, ImageDraw

    crop = pymupdf.Rect(
        max(0.0, union_r.x0 - 4.0), max(0.0, union_r.y0 - 4.0),
        min(ctx.w_pt, union_r.x1 + 4.0), min(ctx.h_pt, union_r.y1 + 4.0),
    )
    if not _crop_passes_page0_guardrails(ctx, crop, cap_r, linked):
        return None
    pix = ctx.page.get_pixmap(dpi=dpi, clip=crop)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    redact_rects, _ = _collect_sensitive_text_rects(ctx.page, crop, author_pats=author_pats)
    _mask_pdf_rects_on_image(ImageDraw.Draw(img), redact_rects, crop, img.size)
    return img


def _find_caption_anchored_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    ordered = sorted(
        ctx.caption_blocks,
        key=lambda item: (1 if item[1].lower().startswith("table") else 0, item[0].y0, item[0].x0),
    )
    for cap_r, cap_txt in ordered:
        is_table = cap_txt.lower().startswith("table")
        is_wide = cap_r.width > 0.50 * ctx.w_pt or (cap_r.x0 < 0.42 * ctx.w_pt and cap_r.x1 > 0.58 * ctx.w_pt)
        x_lo = 0.0 if is_wide else max(0.0, cap_r.x0 - 36.0, 0.45 * ctx.w_pt if cap_r.x0 >= 0.46 * ctx.w_pt else 0.0)
        x_hi = ctx.w_pt if is_wide else min(ctx.w_pt, cap_r.x1 + 36.0, 0.55 * ctx.w_pt if cap_r.x1 <= 0.54 * ctx.w_pt else ctx.w_pt)
        col_prims = [
            p for p in ((ctx.figure_prims + ctx.table_prims) if is_table else ctx.figure_prims)
            if p.x1 > x_lo + 10 and p.x0 < x_hi - 10 and (is_wide or not (p.x0 < x_lo - 40 and p.x1 > x_hi + 40))
        ]
        for direction in (("above", "below") if is_table else ("above",)):
            seeds = [
                p for p in col_prims
                if (
                    -10.0 <= (cap_r.y0 - p.y1) <= 0.10 * ctx.h_pt
                    if direction == "above"
                    else -10.0 <= (p.y0 - cap_r.y1) <= 0.08 * ctx.h_pt
                )
            ]
            if not seeds:
                continue
            scoped = [p for p in col_prims if (p.y1 <= cap_r.y0 + 10.0 if direction == "above" else p.y0 >= cap_r.y1 - 10.0)]
            linked, union = _merge_rect_cluster(seeds, scoped)
            img = _render_verified_page0_crop(ctx, union | cap_r, cap_r, linked, dpi=dpi, author_pats=author_pats)
            if img is not None:
                return img
    return None


def _find_teaser_crop(
    ctx: _Page0Context,
    *,
    dpi: int,
    author_pats: list[re.Pattern[str]],
) -> Any | None:
    if ctx.abstract_y0 is None or ctx.author_end_y1 is None or (ctx.abstract_y0 - ctx.author_end_y1) < 0.11 * ctx.h_pt:
        return None
    teaser_prims = sorted(
        (p for p in ctx.figure_prims if p.y0 >= max(0.08 * ctx.h_pt, ctx.author_end_y1 + 4.0) and p.y1 <= ctx.abstract_y0 - 4.0),
        key=lambda r: (r.y0, r.x0),
    )
    clusters: list[tuple[list[pymupdf.Rect], pymupdf.Rect]] = []
    seen_ids: set[int] = set()
    for p in teaser_prims:
        if id(p) in seen_ids:
            continue
        cl, cu = _merge_rect_cluster([p], teaser_prims)
        seen_ids.update(id(x) for x in cl)
        if cu.width >= 0.25 * ctx.w_pt and cu.height >= 0.09 * ctx.h_pt:
            clusters.append((cl, cu))
    if len(clusters) != 1:
        return None
    cl, cu = clusters[0]
    cap_match = next(
        (cr for cr, _ in ctx.caption_blocks if -8.0 <= (cr.y0 - cu.y1) <= 36.0 and cr.y1 <= ctx.abstract_y0),
        None,
    )
    return _render_verified_page0_crop(ctx, cu | cap_match if cap_match else cu, cap_match, cl, dpi=dpi, author_pats=author_pats)


def _extract_page0_blind_figure(
    page: pymupdf.Page,
    *,
    dpi: int = 110,
    author_pats: list[re.Pattern[str]] = (),
    text_blocks: list[tuple[pymupdf.Rect, str]] | None = None,
    visuals: tuple[list[pymupdf.Rect], list[pymupdf.Rect]] | None = None,
) -> Any | None:
    """Fail-closed extraction of a clean Figure 1 / Table 1 / pre-Abstract teaser from Page 0."""
    w_pt, h_pt = float(page.rect.width) or 612.0, float(page.rect.height) or 792.0
    blocks = _page_text_blocks(page) if text_blocks is None else text_blocks
    vis = _collect_page0_visuals(page, w_pt, h_pt) if visuals is None else visuals
    ctx = _build_page0_context(page, author_pats, blocks, vis)
    return (
        _find_caption_anchored_crop(ctx, dpi=dpi, author_pats=author_pats)
        or _find_teaser_crop(ctx, dpi=dpi, author_pats=author_pats)
    )


def _paste_tile_preserve_aspect(im: Any, tw: int, th: int) -> Any:
    """Resize `im` cleanly into a `(tw, th)` white tile without stretching cropped aspect ratios."""
    from PIL import Image

    if im.width == tw and im.height == th:
        return im
    tile = Image.new("RGB", (tw, th), "white")
    scale = min(float(tw) / max(im.width, 1), float(th) / max(im.height, 1))
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    tile.paste(im.resize((nw, nh), Image.Resampling.LANCZOS), ((tw - nw) // 2, (th - nh) // 2))
    return tile


def render_blind_page_montages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    max_montages: int = 3,
    dpi: int = 110,
    tile_max_width: int = 650,
) -> list[Path]:
    """Render strictly blinded Page 0 figure/table crop (fail-closed) + interior PDF pages into 2x2 JPEG montages.

    Blinding guarantees:
    - On Page 0: never renders the full page; extracts only a verified, fail-closed Figure 1 / Table 1 /
      pre-Abstract teaser crop that avoids banners, footers, copyright boxes, title/author blocks, and
      small isolated icons, with in-crop sensitive text white-masked. Skips Page 0 on any ambiguity.
    - On interior pages (Page 1+): stops at References / Bibliography / Acknowledgments / Funding / Appendix
      (white-masking from mid-page headings downward), white-masks outer margins (9% top/bottom, 6% left/right)
      and bare line numbers outside the body text column,
      white-masks sensitive text boxes (venues, awards/decisions, URLs, emails, arXiv IDs, authors), and masks
      interior graphical/vector badges (repeated Page 0 logos/stamps, badge-text neighbors, and extended-margin icons).
    """
    from PIL import Image, ImageDraw

    pdf_p = Path(pdf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(pdf_p))
    n_pages = len(doc)
    if n_pages == 0:
        doc.close()
        return []

    p0 = doc[0]
    p0_w, p0_h = float(p0.rect.width) or 612.0, float(p0.rect.height) or 792.0
    p0_blocks = _page_text_blocks(p0)
    p0_visuals = _collect_page0_visuals(p0, p0_w, p0_h)
    first_vis_y0 = min(
        (r.y0 for r in (p0_visuals[0] + p0_visuals[1]) if r.width >= 0.20 * p0_w and r.height >= 0.07 * p0_h),
        default=None,
    )
    all_authors = _extract_pdf_known_authors(doc, p0_blocks, first_vis_y0)
    author_pats = [
        p
        for p in (_author_pattern(a) for a in sorted(all_authors, key=len, reverse=True))
        if p is not None
    ]

    page0_digests: set[bytes] = set()
    digest_pages: Counter[bytes] = Counter()
    max_interior = max_montages * 4
    for pidx in range(min(n_pages, 1 + max_interior)):
        p = doc[pidx]
        pw, ph = float(p.rect.width) or 612.0, float(p.rect.height) or 792.0
        seen_on_p = {
            im["digest"]
            for im in (p.get_image_info(hashes=True) or [])
            if im.get("digest") and pymupdf.Rect(im["bbox"]).width <= 0.35 * pw and pymupdf.Rect(im["bbox"]).height <= 0.30 * ph
        }
        if pidx == 0:
            page0_digests = seen_on_p
        for dig in seen_on_p:
            digest_pages[dig] += 1
    blocked_digests = page0_digests | {dig for dig, cnt in digest_pages.items() if cnt >= 2}

    page_imgs: list[Image.Image] = []
    if max_interior > 0:
        p0_crop = _extract_page0_blind_figure(
            p0, dpi=dpi, author_pats=author_pats, text_blocks=p0_blocks, visuals=p0_visuals
        )
        if p0_crop is not None:
            page_imgs.append(p0_crop)

    for page_idx in range(1, min(n_pages, 1 + max_interior)):
        if len(page_imgs) >= max_interior:
            break
        page = doc[page_idx]
        h_pt = float(page.rect.height) or 792.0
        blocks = page.get_text("blocks")

        # Check if a terminal section (Acknowledgments / References / Appendix) starts on this page
        term_y0_frac: float | None = None
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            btxt = str(b[4]).strip()
            if any(
                _is_terminal_heading(btxt, m) and not _is_wrapped_appendix_prose_match(btxt, m)
                for m in _TERMINAL_SECTION_RE.finditer(btxt)
            ):
                y0_f = float(b[1]) / h_pt
                if term_y0_frac is None or y0_f < term_y0_frac:
                    term_y0_frac = y0_f

        # If terminal section begins near top of page (y0 < 15%), stop before this page completely
        if term_y0_frac is not None and term_y0_frac < 0.15:
            break

        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        w, h = img.size
        draw = ImageDraw.Draw(img)

        # Mask sensitive text & interior badges before outer-margin masks
        redact_rects, badge_text_rects = _collect_sensitive_text_rects(
            page, page.rect, author_pats=author_pats
        )
        badge_visual_rects = _find_interior_badge_rects(page, badge_text_rects, blocked_digests)
        line_number_rects = list(_margin_number_lines(page).values())
        _mask_pdf_rects_on_image(draw, [*redact_rects, *badge_visual_rects, *line_number_rects], page.rect, (w, h))

        # Mask running headers/footers and side margins (line numbers / marginalia)
        draw.rectangle([0, 0, w, int(0.09 * h)], fill="white")
        draw.rectangle([0, int(0.91 * h), w, h], fill="white")
        draw.rectangle([0, 0, int(0.06 * w), h], fill="white")
        draw.rectangle([int(0.94 * w), 0, w, h], fill="white")

        # Mask any mid-page Acknowledgments / References / Appendix region and stop afterward
        if term_y0_frac is not None:
            cut_px = max(int(0.09 * h), int((term_y0_frac - 0.01) * h))
            draw.rectangle([0, cut_px, w, h], fill="white")
            page_imgs.append(img)
            break

        page_imgs.append(img)

    doc.close()
    if not page_imgs:
        return []

    montages: list[Path] = []
    for g in range(0, len(page_imgs), 4):
        chunk = page_imgs[g : g + 4]
        tw = max(im.width for im in chunk)
        th = max(im.height for im in chunk)
        scale = min(1.0, float(tile_max_width) / max(tw, 1))
        sw, sh = max(1, int(tw * scale)), max(1, int(th * scale))
        cols = 2 if len(chunk) > 1 else 1
        rows = 2 if len(chunk) > 2 else 1
        grid = Image.new("RGB", (sw * cols, sh * rows), "white")
        for idx, im in enumerate(chunk):
            r_im = _paste_tile_preserve_aspect(im, sw, sh)
            gx = (idx % cols) * sw
            gy = (idx // cols) * sh
            grid.paste(r_im, (gx, gy))
        out_p = out / f"page_m{len(montages) + 1}.jpg"
        grid.save(out_p, format="JPEG", quality=82)
        montages.append(out_p)
    return montages


def compute_equalized_cohort_budget(
    references: list[RawPaper],
    *,
    max_body_chars: int = 70000,
    max_montages: int = 3,
    length_headroom: float = 1.15,
    preserve_technical_appendix: bool = False,
) -> tuple[int, int]:
    """Compute uniform (body_chars, max_montages) caps matched to the reference venue's page format.

    Prevents a long draft (e.g., 13-page preprint) from getting 2x more text and 3x more page
    montages than short-format conference peers (e.g., 6-page DAC/ASP-DAC/DATE papers).
    """
    if not references:
        return max_body_chars, max_montages

    ref_chars: list[int] = []
    ref_body_raw: list[int] = []
    ref_pages: list[int] = []
    for r in references:
        bp = blind_paper(
            r,
            "Paper_00",
            max_body_chars=max_body_chars,
            include_title=False,
            strict=False,
            preserve_technical_appendix=preserve_technical_appendix,
        )
        ref_chars.append(bp.char_count)
        ref_body_raw.append(int((bp.visibility or {}).get("body_chars_raw", bp.char_count)))
        if r.source_path and Path(r.source_path).suffix.lower() == ".pdf" and Path(r.source_path).exists():
            try:
                with pymupdf.open(str(r.source_path)) as doc:
                    ref_pages.append(len(doc))
            except Exception:
                pass

    med_chars = sorted(ref_chars)[len(ref_chars) // 2]
    eff_total = int(round(med_chars * length_headroom))
    if preserve_technical_appendix and ref_body_raw:
        med_body = sorted(ref_body_raw)[len(ref_body_raw) // 2]
        eff_main = int(round(med_body * max(length_headroom, 1.25)))
        eff_chars = min(max_body_chars, max(12000, max(eff_main, eff_total)))
    else:
        eff_chars = min(max_body_chars, max(12000, eff_total))

    eff_montages = max_montages
    if ref_pages:
        med_pages = sorted(ref_pages)[len(ref_pages) // 2]
        if med_pages <= 7:
            eff_montages = min(max_montages, 1)
        elif med_pages <= 11:
            eff_montages = min(max_montages, 2)
    return eff_chars, eff_montages
