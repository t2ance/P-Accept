"""End-to-end static hygiene, packaging, zero-autoresearch, and GUI smoke tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = REPO_ROOT / "src" / "p_accept" / "gui"
STATIC_DIR = GUI_DIR / "static"

BANNED_BUZZWORDS = (
    "seamless",
    "delve",
    "supercharge",
    "cutting-edge",
    "revolutionary",
    "robust",
)


def _iter_gui_files(*exts: str) -> list[Path]:
    assert GUI_DIR.is_dir(), f"Missing GUI directory: {GUI_DIR}"
    return sorted(
        p for p in GUI_DIR.rglob("*") if p.is_file() and (not exts or p.suffix.lower() in exts)
    )


def test_zero_autoresearch_in_gui_code() -> None:
    hits: list[str] = []
    for path in _iter_gui_files(".py", ".html", ".css", ".js"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if "autoresearch" in line.lower() or "auto_research" in line.lower():
                hits.append(f"{path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
    assert not hits, "Found autoresearch references in GUI:\n" + "\n".join(hits)


def test_static_assets_packaging_config() -> None:
    assert (STATIC_DIR / "index.html").is_file()
    assert (STATIC_DIR / "styles.css").is_file()
    for js_name in ("i18n.js", "api.js", "app.js", "viz.js", "rich_text.js"):
        assert (STATIC_DIR / "js" / js_name).is_file(), f"Missing JS module: {js_name}"
    for svg_name in ("atelier_crest_bg.svg", "specimen_emblem.svg"):
        assert (STATIC_DIR / "assets" / svg_name).is_file(), f"Missing SVG asset: {svg_name}"

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    setup_py = (REPO_ROOT / "setup.py").read_text(encoding="utf-8") if (REPO_ROOT / "setup.py").exists() else ""
    combined = f"{pyproject}\n{manifest}\n{setup_py}"
    assert "gui/static" in combined or "gui" in combined, "Packaging files do not mention gui/static assets"
    assert "static/assets/*" in pyproject, "pyproject.toml must package static/assets/*"


def test_no_external_cdns_and_carbon_css_rules() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # Zero external CDN URLs in HTML/CSS
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", html, re.IGNORECASE)
    assert not re.search(r"""@import\s+url\(["']?https?://""", css, re.IGNORECASE)
    assert not re.search(r"""url\(["']?https?://""", css, re.IGNORECASE)

    # Zero transition: all
    assert not re.search(r"transition\s*:\s*all\b", css, re.IGNORECASE), "Found forbidden `transition: all`"

    # Zero <13px font sizes
    small_fonts: list[str] = []
    for match in re.finditer(r"font-size\s*:\s*([0-9]*\.?[0-9]+)\s*px", css, re.IGNORECASE):
        size = float(match.group(1))
        if size < 13.0:
            small_fonts.append(match.group(0))
    assert not small_fonts, f"Found font sizes below 13px in styles.css: {small_fonts}"


def test_js_no_innerhtml_and_no_buzzwords() -> None:
    innerhtml_hits: list[str] = []
    buzzword_hits: list[str] = []
    for path in _iter_gui_files(".js", ".html"):
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            if path.suffix == ".js" and line.strip().startswith("//"):
                continue
            if path.suffix == ".js" and "innerHTML" in line:
                innerhtml_hits.append(f"{path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
            low = line.lower()
            for word in BANNED_BUZZWORDS:
                if re.search(rf"\b{re.escape(word)}\b", low):
                    buzzword_hits.append(f"{path.relative_to(REPO_ROOT)}:{idx} [{word}]: {line.strip()}")
    assert not innerhtml_hits, "Found innerHTML in JS:\n" + "\n".join(innerhtml_hits)
    assert not buzzword_hits, "Found banned buzzwords in UI:\n" + "\n".join(buzzword_hits)


def test_viz_safe_toy_math_and_exports() -> None:
    viz_src = (STATIC_DIR / "js" / "viz.js").read_text(encoding="utf-8")
    for fn_name in (
        "renderCalibrationRuler",
        "renderVhQuadrant",
        "renderDimensionDotPlot",
        "renderPipelineDag",
        "renderProtocolSeal",
    ):
        assert re.search(rf"export\s+(?:async\s+)?function\s+{fn_name}\b", viz_src), f"Missing export: {fn_name}"

    assert "0.55" in viz_src, "Missing Safe-Toy r_V < 0.55 boundary"
    assert "0.25" in viz_src, "Missing Safe-Toy r_H - r_V > 0.25 boundary"
    assert "0.8" in viz_src, "Missing Safe-Toy vertex (0.80, 0.55)"


def test_python_gui_no_swallowed_exceptions() -> None:
    import ast

    py_files = _iter_gui_files(".py")
    progress_py = REPO_ROOT / "src" / "p_accept" / "progress.py"
    if progress_py.is_file():
        py_files.append(progress_py)

    hits: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
            if not is_broad:
                continue
            # Allow only explicit top-level server error boundary that prints/logs traceback and returns 500
            if rel.as_posix() == "src/p_accept/gui/server.py":
                continue
            if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Return, ast.Continue)):
                hits.append(f"{rel}:{node.lineno}: silent broad except")
    assert not hits, "Found broad silent `except Exception:` handlers:\n" + "\n".join(hits)


def test_styles_two_font_limit_and_no_tofu_subscripts() -> None:
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    assert "--font-mono" not in css, "Found forbidden --font-mono* token (strict 2-font rule)"
    assert not re.search(r"transition\s*:\s*all\b", css, re.IGNORECASE)

    for path in _iter_gui_files(".html", ".js", ".css"):
        txt = path.read_text(encoding="utf-8")
        assert "\u1d65" not in txt, f"Found forbidden Unicode subscript U+1D65 in {path.relative_to(REPO_ROOT)}"


def test_non_editable_wheel_packages_gui_static_assets(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import zipfile

    uv_bin = shutil.which("uv")
    if uv_bin is None:
        pytest.skip("uv not installed in environment")
    out_dir = tmp_path / "dist"
    out_dir.mkdir()
    proc = subprocess.run(
        [uv_bin, "build", "--wheel", "--no-build-isolation", "--out-dir", str(out_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            [uv_bin, "build", "--wheel", "--out-dir", str(out_dir)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
    assert proc.returncode == 0, f"wheel build failed: {proc.stdout}\n{proc.stderr}"
    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1
    required = {
        "p_accept/gui/static/index.html",
        "p_accept/gui/static/styles.css",
        "p_accept/gui/static/js/app.js",
        "p_accept/gui/static/js/viz.js",
        "p_accept/gui/static/js/api.js",
        "p_accept/gui/static/js/i18n.js",
        "p_accept/gui/static/js/rich_text.js",
        "p_accept/gui/static/assets/atelier_crest_bg.svg",
        "p_accept/gui/static/assets/specimen_emblem.svg",
    }
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
    missing = sorted(required - names)
    assert not missing, f"Missing static assets in wheel {wheels[0].name}: {missing}"
    # Clean any stray build/ directory created by setuptools
    build_dir = REPO_ROOT / "build"
    if build_dir.is_dir():
        shutil.rmtree(build_dir, ignore_errors=True)

