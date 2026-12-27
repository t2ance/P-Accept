"""Regression tests for GUI rich_text.js heading/paragraph handling (issue #161)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RICH_TEXT_JS = REPO_ROOT / "src" / "p_accept" / "gui" / "static" / "js" / "rich_text.js"


def _run_render_rich_text(markdown: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    script = """
import { pathToFileURL } from "node:url";

class MockNode {
  constructor(tag, text = null) {
    this.tagName = tag;
    this.className = "";
    this.children = [];
    this.attributes = {};
    this._text = text;
  }
  get firstChild() {
    return this.children[0] ?? null;
  }
  get textContent() {
    if (this._text !== null) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }
  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }
  appendChild(child) {
    if (child.tagName === "#fragment") {
      for (const grand of child.children) this.children.push(grand);
    } else {
      this.children.push(child);
    }
    return child;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(n);
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    return child;
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  toJSON() {
    return {
      tag: this.tagName,
      className: this.className,
      text: this.textContent,
      children: this.children.map((c) => c.toJSON()),
    };
  }
}

globalThis.document = {
  createElement: (tag) => new MockNode(tag),
  createDocumentFragment: () => new MockNode("#fragment"),
  createTextNode: (text) => new MockNode("#text", String(text)),
};

const { renderRichText } = await import(pathToFileURL(process.argv[1]).href);
const container = new MockNode("div");
renderRichText(container, process.argv[2]);
process.stdout.write(JSON.stringify(container.toJSON()));
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script, str(RICH_TEXT_JS), markdown],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return json.loads(proc.stdout)


def _doc_children(tree: dict) -> list[dict]:
    assert len(tree["children"]) == 1
    root = tree["children"][0]
    assert root["tag"] == "div" and root["className"] == "rich-doc"
    return root["children"]


def test_h5_and_h6_headings_render_as_h6() -> None:
    children = _doc_children(_run_render_rich_text("##### Level 5 Heading\n###### Level 6 Heading"))
    assert len(children) == 2
    assert children[0]["tag"] == "h6"
    assert children[0]["className"] == "rich-h rich-h5"
    assert children[0]["text"] == "Level 5 Heading"
    assert children[1]["tag"] == "h6"
    assert children[1]["className"] == "rich-h rich-h6"
    assert children[1]["text"] == "Level 6 Heading"


@pytest.mark.parametrize(
    ("markdown", "expected_text"),
    [
        ("#1 ranked paper\ncontinues on next line", "#1 ranked paper continues on next line"),
        ("#include <stdio.h>", "#include <stdio.h>"),
        ("#", "#"),
        ("####### seven hashes", "####### seven hashes"),
    ],
)
def test_non_heading_hash_lines_terminate_as_paragraph(markdown: str, expected_text: str) -> None:
    children = _doc_children(_run_render_rich_text(markdown))
    assert len(children) == 1
    assert children[0]["tag"] == "p"
    assert children[0]["className"] == "rich-p"
    assert children[0]["text"] == expected_text


def test_table_row_starting_with_hash_number_stays_in_table() -> None:
    markdown = "| Rank | Item |\n| --- | --- |\n#1 | foo"
    children = _doc_children(_run_render_rich_text(markdown))
    assert len(children) == 1
    assert children[0]["tag"] == "div" and children[0]["className"] == "table-wrap"
    table = children[0]["children"][0]
    assert table["tag"] == "table"
    tbody = table["children"][1]
    assert tbody["tag"] == "tbody"
    assert len(tbody["children"]) == 1
    row_cells = [td["text"] for td in tbody["children"][0]["children"]]
    assert row_cells == ["#1", "foo"]
