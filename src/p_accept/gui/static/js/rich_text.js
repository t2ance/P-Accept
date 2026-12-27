// Zero-dependency, XSS-safe Markdown + LaTeX/KaTeX math DOM typesetter.
// Uses document.createElement / textContent exclusively (never innerHTML).

const GREEK_AND_SYMBOLS = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ϵ", varepsilon: "ε",
  zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ", iota: "ι", kappa: "κ",
  lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", varpi: "ϖ", rho: "ρ",
  varrho: "ϱ", sigma: "σ", varsigma: "ς", tau: "τ", upsilon: "υ", phi: "ϕ",
  varphi: "φ", chi: "χ", psi: "ψ", omega: "ω",
  Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π",
  Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
  in: "∈", notin: "∉", ni: "∋", subset: "⊂", subseteq: "⊆", supset: "⊃",
  supseteq: "⊇", cup: "∪", cap: "∩", emptyset: "∅", varnothing: "∅",
  le: "≤", leq: "≤", ge: "≥", geq: "≥", ne: "≠", neq: "≠", approx: "≈",
  sim: "∼", simeq: "≃", cong: "≅", equiv: "≡", propto: "∝", ll: "≪", gg: "≫",
  times: "×", cdot: "·", circ: "∘", bullet: "•", pm: "±", mp: "∓", div: "÷",
  oplus: "⊕", otimes: "⊗", star: "⋆", ast: "∗",
  to: "→", rightarrow: "→", leftarrow: "←", leftrightarrow: "↔",
  Rightarrow: "⇒", Leftarrow: "⇐", Leftrightarrow: "⇔", iff: "⇔",
  implies: "⇒", mapsto: "↦", uparrow: "↑", downarrow: "↓",
  infty: "∞", partial: "∂", nabla: "∇", forall: "∀", exists: "∃", neg: "¬",
  land: "∧", lor: "∨", top: "⊤", bot: "⊥", perp: "⊥", parallel: "∥",
  sum: "∑", prod: "∏", int: "∫", iint: "∬", oint: "∮",
  ldots: "…", cdots: "⋯", dots: "…", vdots: "⋮", ddots: "⋱",
  langle: "⟨", rangle: "⟩", lfloor: "⌊", rfloor: "⌋", lceil: "⌈", rceil: "⌉",
  mid: "|", Vert: "‖", "|": "‖",
  "%": "%", "_": "_", "{": "{", "}": "}", "&": "&", "#": "#", "$": "$",
  ",": "\u2009", ";": "\u2005", ":": "\u2005", "!": "", quad: "\u2001", qquad: "\u2001\u2001", " ": " ",
};

const BLACKBOARD_MAP = {
  E: "𝔼", R: "ℝ", N: "ℕ", Z: "ℤ", Q: "ℚ", C: "ℂ", P: "ℙ", I: "𝕀", "1": "𝟙",
};

const CALLIGRAPHIC_MAP = {
  A: "𝒜", B: "ℬ", C: "𝒞", D: "𝒟", E: "ℰ", F: "ℱ", G: "𝒢", H: "ℋ", I: "ℐ",
  L: "ℒ", M: "ℳ", N: "𝒩", O: "𝒪", P: "𝒫", Q: "𝒬", R: "ℛ", S: "𝒮", T: "𝒯",
  U: "𝒰", V: "𝒱", W: "𝒲", X: "𝒳", Y: "𝒴", Z: "𝒵",
};

const UPRIGHT_OPS = new Set([
  "log", "ln", "exp", "sin", "cos", "tan", "min", "max", "arg", "argmax", "argmin",
  "sup", "inf", "lim", "Pr", "det", "dim", "ker", "Var", "Cov", "logit", "expit", "clip",
]);

const ACCENT_COMB = {
  hat: "\u0302", widehat: "\u0302", bar: "\u0304", overline: "\u0304",
  tilde: "\u0303", widetilde: "\u0303", vec: "\u20D7", dot: "\u0307",
};

function mk(tag, cls = "", text = null) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== null && text !== undefined) n.textContent = String(text);
  return n;
}

function readBracedGroup(src, pos) {
  let i = pos;
  while (i < src.length && src[i] === " ") i += 1;
  if (i >= src.length) return { content: "", next: i };
  if (src[i] !== "{") {
    if (src[i] === "\\") {
      const m = src.slice(i + 1).match(/^([A-Za-z]+|.)/);
      if (m) return { content: "\\" + m[1], next: i + 1 + m[1].length };
    }
    return { content: src[i], next: i + 1 };
  }
  let depth = 0;
  const start = i + 1;
  for (let j = i; j < src.length; j += 1) {
    if (src[j] === "\\" && j + 1 < src.length) {
      j += 1;
      continue;
    }
    if (src[j] === "{") depth += 1;
    else if (src[j] === "}") {
      depth -= 1;
      if (depth === 0) return { content: src.slice(start, j), next: j + 1 };
    }
  }
  return { content: src.slice(start), next: src.length };
}

function renderLatexSequence(src) {
  const frag = document.createDocumentFragment();
  let i = 0;

  const appendAtom = (node) => {
    frag.appendChild(node);
    return node;
  };

  while (i < src.length) {
    const ch = src[i];
    if (ch === " " || ch === "\t" || ch === "\n") {
      i += 1;
      continue;
    }
    if (ch === "{") {
      const grp = readBracedGroup(src, i);
      const wrap = mk("span", "m-group");
      wrap.appendChild(renderLatexSequence(grp.content));
      appendAtom(wrap);
      i = grp.next;
      continue;
    }
    if (ch === "^" || ch === "_") {
      const grp = readBracedGroup(src, i + 1);
      const script = mk(ch === "^" ? "sup" : "sub", ch === "^" ? "m-sup" : "m-sub");
      script.appendChild(renderLatexSequence(grp.content));
      appendAtom(script);
      i = grp.next;
      continue;
    }
    if (ch === "\\") {
      const m = src.slice(i + 1).match(/^([A-Za-z]+|.)/);
      if (!m) {
        i += 1;
        continue;
      }
      const cmd = m[1];
      i += 1 + cmd.length;

      if (cmd === "begin" || cmd === "end") {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        continue;
      }
      if (cmd === "\\") {
        appendAtom(mk("span", "m-br"));
        continue;
      }
      if (cmd === "left" || cmd === "right" || cmd === "big" || cmd === "Big" || cmd === "bigl" || cmd === "bigr") {
        while (i < src.length && src[i] === " ") i += 1;
        if (src[i] === ".") {
          i += 1;
        }
        continue;
      }
      if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
        const num = readBracedGroup(src, i);
        const den = readBracedGroup(src, num.next);
        i = den.next;
        const frac = mk("span", "m-frac");
        const numEl = mk("span", "m-num");
        numEl.appendChild(renderLatexSequence(num.content));
        const denEl = mk("span", "m-den");
        denEl.appendChild(renderLatexSequence(den.content));
        frac.append(numEl, denEl);
        appendAtom(frac);
        continue;
      }
      if (cmd === "sqrt") {
        let rootIdx = null;
        while (i < src.length && src[i] === " ") i += 1;
        if (src[i] === "[") {
          const close = src.indexOf("]", i + 1);
          if (close > i) {
            rootIdx = src.slice(i + 1, close);
            i = close + 1;
          }
        }
        const arg = readBracedGroup(src, i);
        i = arg.next;
        const wrap = mk("span", "m-sqrt");
        if (rootIdx) wrap.appendChild(mk("sup", "m-root-idx", rootIdx));
        wrap.appendChild(mk("span", "m-rad", "√"));
        const body = mk("span", "m-radicand");
        body.appendChild(renderLatexSequence(arg.content));
        wrap.appendChild(body);
        appendAtom(wrap);
        continue;
      }
      if (cmd === "text" || cmd === "textrm" || cmd === "mathrm" || cmd === "operatorname") {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        appendAtom(mk("span", "m-text", arg.content));
        continue;
      }
      if (cmd === "mathbf" || cmd === "boldsymbol" || cmd === "bm") {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        const b = mk("strong", "m-bf");
        b.appendChild(renderLatexSequence(arg.content));
        appendAtom(b);
        continue;
      }
      if (cmd === "mathbb") {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        const mapped = arg.content.split("").map((c) => BLACKBOARD_MAP[c] || c).join("");
        appendAtom(mk("span", "m-bb", mapped));
        continue;
      }
      if (cmd === "mathcal") {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        const mapped = arg.content.split("").map((c) => CALLIGRAPHIC_MAP[c] || c).join("");
        appendAtom(mk("span", "m-cal", mapped));
        continue;
      }
      if (ACCENT_COMB[cmd]) {
        const arg = readBracedGroup(src, i);
        i = arg.next;
        const base = arg.content.trim();
        if (base.length === 1) {
          appendAtom(mk("var", "m-var", base + ACCENT_COMB[cmd]));
        } else {
          const span = mk("span", cmd === "bar" || cmd === "overline" ? "m-overline" : "m-accent");
          span.appendChild(renderLatexSequence(arg.content));
          appendAtom(span);
        }
        continue;
      }
      if (UPRIGHT_OPS.has(cmd)) {
        appendAtom(mk("span", "m-op", cmd));
        continue;
      }
      if (Object.prototype.hasOwnProperty.call(GREEK_AND_SYMBOLS, cmd)) {
        const sym = GREEK_AND_SYMBOLS[cmd];
        if (sym) {
          const isRel = /[=≤≥≠≈∼∈∉→⇒↔×·±+\-⊂⊆∪∩]/.test(sym);
          appendAtom(mk("span", isRel ? "m-rel" : "m-sym", sym));
        }
        continue;
      }
      appendAtom(mk("span", "m-op", cmd));
      continue;
    }
    if (ch === "~") {
      appendAtom(document.createTextNode("\u00A0"));
      i += 1;
      continue;
    }
    if (ch === "&") {
      appendAtom(mk("span", "m-align", "\u2005"));
      i += 1;
      continue;
    }
    if (/[A-Za-z]/.test(ch)) {
      appendAtom(mk("var", "m-var", ch));
      i += 1;
      continue;
    }
    if (/[0-9.]/.test(ch)) {
      let j = i;
      while (j < src.length && /[0-9.]/.test(src[j])) j += 1;
      appendAtom(mk("span", "m-num", src.slice(i, j)));
      i = j;
      continue;
    }
    if (/[=<>+\-]/.test(ch)) {
      const disp = ch === "-" ? "−" : ch;
      appendAtom(mk("span", "m-rel", disp));
      i += 1;
      continue;
    }
    appendAtom(mk("span", "m-punct", ch));
    i += 1;
  }
  return frag;
}

export function renderLatexNode(expr, displayMode = false) {
  const host = mk(displayMode ? "div" : "span", displayMode ? "math-display" : "math-inline");
  host.setAttribute("role", "math");
  host.setAttribute("aria-label", expr.trim());
  host.appendChild(renderLatexSequence(expr.trim()));
  return host;
}

function safeHref(url) {
  if (typeof url !== "string") return null;
  const trimmed = url.trim();
  return /^https?:\/\/[^\s]+$/i.test(trimmed) ? trimmed : null;
}

export function renderInlineRich(text) {
  const frag = document.createDocumentFragment();
  if (!text) return frag;
  const src = String(text);
  // Priority: inline code, display/inline LaTeX ($...$, \(...\)), bold, italic, links
  const tokenRe = /`([^`]+)`|\\\(([\s\S]+?)\\\)|\$([^$\n]+?)\$|\*\*([^*\n]+?)\*\*|\*([^*\n]+?)\*|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(src)) !== null) {
    if (m.index > last) {
      frag.appendChild(document.createTextNode(src.slice(last, m.index)));
    }
    if (m[1] !== undefined) {
      frag.appendChild(mk("code", "rich-code-inline", m[1]));
    } else if (m[2] !== undefined) {
      frag.appendChild(renderLatexNode(m[2], false));
    } else if (m[3] !== undefined) {
      const inner = m[3].trim();
      // Guard currency like "$100" when followed by prose without math cues
      if (/^\d+(?:,\d{3})*(?:\.\d+)?$/.test(inner) && !/[\\^_{}=<>]/.test(inner)) {
        frag.appendChild(document.createTextNode(m[0]));
      } else {
        frag.appendChild(renderLatexNode(inner, false));
      }
    } else if (m[4] !== undefined) {
      const strong = mk("strong");
      strong.appendChild(renderInlineRich(m[4]));
      frag.appendChild(strong);
    } else if (m[5] !== undefined) {
      const em = mk("em");
      em.appendChild(renderInlineRich(m[5]));
      frag.appendChild(em);
    } else if (m[6] !== undefined && m[7] !== undefined) {
      const href = safeHref(m[7]);
      if (href) {
        const a = mk("a", "rich-link", m[6]);
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        frag.appendChild(a);
      } else {
        frag.appendChild(document.createTextNode(m[0]));
      }
    }
    last = tokenRe.lastIndex;
  }
  if (last < src.length) {
    frag.appendChild(document.createTextNode(src.slice(last)));
  }
  return frag;
}

function normalizeAcademicMarkdown(raw) {
  let txt = String(raw || "").replace(/\r\n?/g, "\n");
  // Isolate inline display-math blocks $$...$$ and \[...\] onto separate lines
  txt = txt.replace(/([^\n])\s*(\$\$[\s\S]+?\$\$)/g, "$1\n\n$2");
  txt = txt.replace(/(\$\$[\s\S]+?\$\$)\s*([^\n])/g, "$1\n\n$2");
  txt = txt.replace(/([^\n])\s*(\\\[[\s\S]+?\\\])/g, "$1\n\n$2");
  txt = txt.replace(/(\\\[[\s\S]+?\\\])\s*([^\n])/g, "$1\n\n$2");
  // PDF-extracted anonymized excerpts frequently collapse `# [Paper_01] ## Abstract Body...` onto one line
  txt = txt.replace(/(#{1,4}\s+\[Paper_\d+\])\s+(?=#{1,4}\s)/g, "$1\n\n");
  txt = txt.replace(
    /(^|\n)(#{1,4}\s+(?:\d+(?:\.\d+)*\.?\s+)?(?:Abstract|Introduction|Background|Related Work|Method|Methodology|Approach|Experiments|Evaluation|Results|Discussion|Limitations|Conclusion|Conclusions|Appendix(?:\s+[A-Z0-9]+)?))\s+(?=[A-Za-z0-9$("[\u4e00-\u9fff])/g,
    "$1$2\n\n",
  );
  return txt;
}

const HEADING_LINE_RE = /^#{1,6}\s+/;

function isTableDivider(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
}

function parseTableRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

export function renderRichText(container, rawText) {
  while (container.firstChild) container.removeChild(container.firstChild);
  const text = normalizeAcademicMarkdown(rawText).trim();
  if (!text) return;

  const root = mk("div", "rich-doc");
  const lines = text.split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      root.appendChild(mk("pre", "rich-code-block", codeLines.join("\n")));
      continue;
    }

    // Display math block $$...$$ or \[...\]
    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
      const isDollar = trimmed.startsWith("$$");
      const endTok = isDollar ? "$$" : "\\]";
      const startTokLen = 2;
      if (trimmed.length > 4 && trimmed.endsWith(endTok)) {
        root.appendChild(renderLatexNode(trimmed.slice(startTokLen, -endTok.length), true));
        i += 1;
        continue;
      }
      const mathLines = [trimmed.slice(startTokLen)];
      i += 1;
      while (i < lines.length && !lines[i].trim().endsWith(endTok)) {
        mathLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) {
        const lastLine = lines[i].trim();
        mathLines.push(lastLine.slice(0, -endTok.length));
        i += 1;
      }
      root.appendChild(renderLatexNode(mathLines.join("\n"), true));
      continue;
    }

    // Headings
    const hMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      const tag = lvl === 1 ? "h3" : lvl === 2 ? "h4" : lvl === 3 ? "h5" : "h6";
      const h = mk(tag, `rich-h rich-h${lvl}`);
      h.appendChild(renderInlineRich(hMatch[2]));
      root.appendChild(h);
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      root.appendChild(mk("hr", "rich-hr"));
      i += 1;
      continue;
    }

    // Markdown table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const headers = parseTableRow(trimmed);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|") && !HEADING_LINE_RE.test(lines[i].trim())) {
        bodyRows.push(parseTableRow(lines[i]));
        i += 1;
      }
      const table = mk("table", "data-table");
      const thead = mk("thead");
      const htr = mk("tr");
      headers.forEach((cell) => {
        const th = mk("th");
        th.appendChild(renderInlineRich(cell));
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      const tbody = mk("tbody");
      bodyRows.forEach((row) => {
        const tr = mk("tr");
        headers.forEach((_, idx) => {
          const td = mk("td");
          td.appendChild(renderInlineRich(row[idx] || ""));
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      table.append(thead, tbody);
      const wrap = mk("div", "table-wrap");
      wrap.appendChild(table);
      root.appendChild(wrap);
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const qLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        qLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      const bq = mk("blockquote", "rich-quote");
      bq.appendChild(renderInlineRich(qLines.join(" ")));
      root.appendChild(bq);
      continue;
    }

    // Unordered or ordered list
    const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (ulMatch || olMatch) {
      const isOl = Boolean(olMatch);
      const listEl = mk(isOl ? "ol" : "ul", "rich-list");
      const itemRe = isOl ? /^\d+\.\s+(.+)$/ : /^[-*•]\s+(.+)$/;
      while (i < lines.length) {
        const m = lines[i].trim().match(itemRe);
        if (!m) break;
        const li = mk("li");
        li.appendChild(renderInlineRich(m[1]));
        listEl.appendChild(li);
        i += 1;
      }
      root.appendChild(listEl);
      continue;
    }

    // Paragraph (join contiguous plain lines)
    const pLines = [];
    while (
      i < lines.length
      && lines[i].trim()
      && !HEADING_LINE_RE.test(lines[i].trim())
      && !lines[i].trim().startsWith("```")
      && !lines[i].trim().startsWith("$$")
      && !lines[i].trim().startsWith("\\[")
      && !lines[i].trim().startsWith(">")
      && !/^[-*•]\s+/.test(lines[i].trim())
      && !/^\d+\.\s+/.test(lines[i].trim())
      && !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1]))
    ) {
      pLines.push(lines[i].trim());
      i += 1;
    }
    // Guarantee monotonic progress on lines starting with block sigils not claimed above.
    if (pLines.length === 0) {
      pLines.push(trimmed);
      i += 1;
    }
    const p = mk("p", "rich-p");
    p.appendChild(renderInlineRich(pLines.join(" ")));
    root.appendChild(p);
  }

  container.appendChild(root);
}
