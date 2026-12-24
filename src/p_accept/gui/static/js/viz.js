/**
 * P-Accept v4.2: Pure SVG Archival Optical Metrology Visualizations
 *
 * Exports 5 zero-dependency, XSS-safe (DOM createElementNS + textContent) renderers:
 *   - renderCalibrationRuler(container, calibration, opts)
 *   - renderVhQuadrant(container, payload, opts)
 *   - renderDimensionDotPlot(container, ranking, opts)
 *   - renderPipelineDag(container, stages, opts)
 *   - renderProtocolSeal(container, audit, opts)
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const COLORS = Object.freeze({
  canvas: "#F4F6F9",
  surface: "#FFFFFF",
  recessed: "#EAEFF5",
  ink: "#0F172A",
  inkSecondary: "#475569",
  hairline: "#CBD5E1",
  strong: "#94A3B8",
  hcBorder: "#64748B",
  cobalt: "#1D4ED8",
  cobaltBg: "#EFF6FF",
  cobaltSoft: "rgba(29, 78, 216, 0.14)",
  emerald: "#047857",
  emeraldSoft: "rgba(4, 120, 87, 0.11)",
  emeraldStrong: "rgba(4, 120, 87, 0.21)",
  amber: "#B45309",
  amberSoft: "rgba(180, 83, 9, 0.13)",
  crimson: "#BE123C",
  crimsonSoft: "rgba(190, 18, 60, 0.11)",
  slateSoft: "rgba(29, 78, 216, 0.07)",
});

const FONT_SANS =
  'system-ui, -apple-system, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif';
const FONT_SERIF = 'Georgia, "Times New Roman", "Songti SC", "Noto Serif CJK SC", serif';
const TABULAR = "tabular-nums lining-nums";

const DEFAULT_CUTOFFS = Object.freeze([0, 0.15, 0.35, 0.65, 0.85]);

const CUTOFF_KEYS = Object.freeze([
  "reject",
  "borderline_reject",
  "borderline_accept",
  "accept",
  "strong_accept",
]);

const BAND_META = Object.freeze([
  { key: "reject", en: "Reject", zh: "拒稿", fill: COLORS.crimsonSoft, hatch: COLORS.crimson },
  { key: "borderline_reject", en: "B. Rej.", zh: "偏拒", fill: COLORS.amberSoft, hatch: COLORS.amber },
  { key: "borderline_accept", en: "B. Acc.", zh: "偏录", fill: COLORS.slateSoft, hatch: COLORS.cobalt },
  { key: "accept", en: "Accept", zh: "录用", fill: COLORS.emeraldSoft, hatch: COLORS.emerald },
  { key: "strong_accept", en: "Strong", zh: "强录", fill: COLORS.emeraldStrong, hatch: COLORS.emerald },
]);

const DIM_SPECS = Object.freeze([
  { key: "novelty", en: "Novelty", zh: "创新性" },
  { key: "methodology", en: "Methodology", zh: "方法严谨" },
  { key: "experiments", en: "Experiments", zh: "实验充分" },
  { key: "clarity", en: "Clarity", zh: "表达清晰" },
  { key: "veto_resistance", en: "Veto Resist.", zh: "抗否决力" },
  { key: "overall", en: "Overall", zh: "综合排名", isSummary: true },
]);

const DAG_ROW_1 = Object.freeze([
  { id: "preflight", en: "Pre-flight", zh: "预检" },
  { id: "peers", en: "Peers", zh: "同行检索" },
  { id: "blinding", en: "Blinding", zh: "匿名脱敏" },
  { id: "stage_a", en: "Stage A", zh: "A 独立评" },
  { id: "stage_b", en: "Stage B", zh: "B 列表排" },
  { id: "sanity", en: "Sanity", zh: "一致校验" },
]);

const DAG_ROW_2 = Object.freeze([
  { id: "stage_c1", en: "C1 Pros.", zh: "C1 质询" },
  { id: "stage_c2", en: "C2 Def.", zh: "C2 辩护" },
  { id: "stage_c3", en: "C3 Judge", zh: "C3 终审" },
  { id: "stage_d", en: "Stage D", zh: "D 校准" },
  { id: "stage_2", en: "Stage 2", zh: "二阶 Oral" },
  { id: "pdf_render", en: "PDF Out", zh: "报告导出" },
]);

const STATE_LABELS = Object.freeze({
  pending: { en: "WAIT", zh: "待执行" },
  running: { en: "RUN", zh: "运行中" },
  completed: { en: "DONE", zh: "完成" },
  skipped: { en: "SKIP", zh: "跳过" },
  failed: { en: "FAIL", zh: "失败" },
  cancelled: { en: "STOP", zh: "已取消" },
});

const SEAL_PALETTE = Object.freeze({
  verified: {
    color: COLORS.emerald,
    bg: "rgba(4, 120, 87, 0.08)",
    en: "VERIFIED",
    zh: "标准验证",
    ariaEn: "Standard protocol verified",
    ariaZh: "标准协议已验证",
  },
  override: {
    color: COLORS.amber,
    bg: "rgba(180, 83, 9, 0.09)",
    en: "OVERRIDE",
    zh: "偏离豁免",
    ariaEn: "Non-standard protocol override",
    ariaZh: "非标准协议豁免",
  },
  reject: {
    color: COLORS.crimson,
    bg: "rgba(190, 18, 60, 0.09)",
    en: "REJECT",
    zh: "拒稿拦截",
    ariaEn: "Page limit reject",
    ariaZh: "页数超限拦截",
  },
});

let uidCounter = 0;

function nextId(prefix) {
  uidCounter += 1;
  return `pacc-${prefix}-${uidCounter}`;
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

function toFinite(value, fallback = null) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function fmtPct(value, digits = 1) {
  const num = toFinite(value, null);
  return num === null ? "N/A" : `${(num * 100).toFixed(digits)}%`;
}

function resolveOpts(opts) {
  const safe = opts && typeof opts === "object" ? opts : {};
  return {
    lang: safe.lang === "zh" ? "zh" : "en",
    highContrast: Boolean(safe.highContrast),
    lowPower: Boolean(safe.lowPower),
  };
}

function labelOf(item, lang) {
  return lang === "zh" ? item.zh : item.en;
}

function svgEl(tag, attrs = {}, parent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val !== null && val !== undefined) el.setAttribute(key, String(val));
  }
  if (parent) parent.appendChild(el);
  return el;
}

function svgText(parent, text, attrs = {}) {
  const el = svgEl("text", attrs, parent);
  el.textContent = String(text);
  return el;
}

function addTitle(el, text) {
  const title = svgEl("title", {}, el);
  title.textContent = String(text);
  return el;
}

function makeSvg(width, height, ariaLabel) {
  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: "100%",
    role: "img",
    "aria-label": ariaLabel,
    preserveAspectRatio: "xMidYMid meet",
  });
  svg.style.display = "block";
  svg.style.maxWidth = "100%";
  svg.style.height = "auto";
  svg.style.fontFamily = FONT_SANS;
  return svg;
}

function mountSvg(container, svg) {
  if (container && typeof container.replaceChildren === "function") {
    container.replaceChildren(svg);
  }
}

function addHatchPattern(defs, spec) {
  const pat = svgEl(
    "pattern",
    {
      id: spec.id,
      width: spec.spacing,
      height: spec.spacing,
      patternUnits: "userSpaceOnUse",
      patternTransform: `rotate(${spec.angle})`,
    },
    defs,
  );
  svgEl(
    "line",
    {
      x1: 0,
      y1: 0,
      x2: 0,
      y2: spec.spacing,
      stroke: spec.color,
      "stroke-width": spec.strokeWidth,
      "stroke-opacity": spec.opacity,
    },
    pat,
  );
  return `url(#${spec.id})`;
}

/** Exact C^1 Hermite Safe-Toy guard from src/p_accept/calibration.py:compute_v41_toy_guard. */
function computeToyGuard(rV, rH, lam = 4.0) {
  const rv = clamp(rV, 0, 1);
  const rh = clamp(rH, 0, 1);
  const t = clamp((0.55 - rv) / 0.15, 0, 1);
  const smoothRamp = t * t * (3 - 2 * t);
  const scissorExcess = Math.max(0, rh - rv - 0.25);
  return Math.exp(-lam * smoothRamp * (1 - rv) * scissorExcess);
}

function parseCutoffs(calibration) {
  const raw = calibration?.positioning?.venue_cutoffs;
  const values = [];
  for (let i = 0; i < CUTOFF_KEYS.length; i += 1) {
    const key = CUTOFF_KEYS[i];
    const fromDict = raw && !Array.isArray(raw) ? toFinite(raw[key], null) : null;
    const fromArr = Array.isArray(raw) ? toFinite(raw[i], null) : null;
    const base = fromDict ?? fromArr ?? DEFAULT_CUTOFFS[i];
    const prev = i === 0 ? 0 : values[i - 1];
    values.push(clamp(i === 0 ? 0 : Math.max(prev, base), 0, 1));
  }
  return values;
}

function drawRulerBands(svg, defs, geo, cfg) {
  const { x0, span, y, h, cutoffs } = geo;
  const borderColor = cfg.highContrast ? COLORS.hcBorder : COLORS.strong;
  const group = svgEl("g", {}, svg);
  for (let i = 0; i < BAND_META.length; i += 1) {
    const band = BAND_META[i];
    const lo = cutoffs[i];
    const hi = i + 1 < cutoffs.length ? cutoffs[i + 1] : 1;
    const bx = x0 + lo * span;
    const bw = Math.max(0, (hi - lo) * span);
    const rectGroup = svgEl("g", {}, group);
    svgEl("rect", { x: bx, y, width: bw, height: h, fill: band.fill }, rectGroup);
    if (cfg.highContrast && bw > 0) {
      const patUrl = addHatchPattern(defs, {
        id: nextId("rc-hatch"),
        spacing: 7,
        angle: i % 2 === 0 ? 45 : -45,
        color: band.hatch,
        strokeWidth: 1.2,
        opacity: 0.34,
      });
      svgEl("rect", { x: bx, y, width: bw, height: h, fill: patUrl }, rectGroup);
    }
    if (i > 0 && bw > 0) {
      svgEl("line", { x1: bx, y1: y, x2: bx, y2: y + h, stroke: borderColor, "stroke-width": 0.9 }, rectGroup);
    }
    if (bw >= 56) {
      svgText(rectGroup, labelOf(band, cfg.lang), {
        x: bx + bw / 2,
        y: y + h + 35,
        "text-anchor": "middle",
        "font-size": 11.5,
        "font-weight": 500,
        fill: cfg.highContrast ? COLORS.ink : band.hatch,
      });
    }
    addTitle(rectGroup, `${labelOf(band, cfg.lang)}: ${fmtPct(lo, 1)} – ${fmtPct(hi, 1)}`);
  }
  svgEl(
    "rect",
    { x: x0, y, width: span, height: h, fill: "none", stroke: borderColor, "stroke-width": cfg.highContrast ? 1.4 : 1 },
    group,
  );
}

function drawRulerTicks(svg, geo, cfg) {
  const { x0, span, y, h } = geo;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const color = cfg.highContrast ? COLORS.ink : COLORS.inkSecondary;
  const g = svgEl("g", {}, svg);
  for (const t of ticks) {
    const tx = x0 + t * span;
    svgEl("line", { x1: tx, y1: y + h, x2: tx, y2: y + h + 5, stroke: color, "stroke-width": 1 }, g);
    const anchor = t === 0 ? "start" : t === 1 ? "end" : "middle";
    svgText(g, `${Math.round(t * 100)}%`, {
      x: tx,
      y: y + h + 17,
      "text-anchor": anchor,
      "font-size": 11.5,
      fill: color,
      "font-variant-numeric": TABULAR,
    });
  }
}

function appendSubLabel(textEl, parts) {
  for (const part of parts) {
    if (part.sub) {
      const sub = svgEl("tspan", { dy: "3", "font-size": part.size ?? 10 }, textEl);
      sub.textContent = part.sub;
      const reset = svgEl("tspan", { dy: "-3" }, textEl);
      reset.textContent = part.after ?? "";
    } else if (part.text) {
      const span = svgEl("tspan", {}, textEl);
      span.textContent = part.text;
    }
  }
  return textEl;
}

function drawRulerCallouts(g, geo, spec, cfg) {
  const { x0, span, y } = geo;
  const { xP, xPi, pAccept, piV } = spec;
  const piFill = cfg.highContrast ? COLORS.ink : COLORS.inkSecondary;
  const pHalf = 36;
  const piHalf = 26;

  const pX = xP === null ? null : clamp(xP, x0 + pHalf, x0 + span - pHalf);
  const piX = xPi === null ? null : clamp(xPi, x0 + piHalf, x0 + span - piHalf);
  const stagger = pX !== null && piX !== null && (Math.abs(xP - xPi) < 56 || Math.abs(pX - piX) < pHalf + piHalf + 8);

  if (pX !== null) {
    svgText(g, `P = ${fmtPct(pAccept)}`, {
      x: pX,
      y: y - 12,
      "text-anchor": "middle",
      "font-size": 12.5,
      "font-weight": 700,
      fill: COLORS.cobalt,
      "font-variant-numeric": TABULAR,
    });
  }
  if (piX !== null) {
    const piEl = svgEl(
      "text",
      {
        x: piX,
        y: stagger ? y - 25 : y - 12,
        "text-anchor": "middle",
        "font-size": 11.5,
        "font-weight": 600,
        fill: piFill,
        "font-variant-numeric": TABULAR,
      },
      g,
    );
    appendSubLabel(piEl, [
      { text: "π" },
      { sub: "v", size: 9.5, after: ` ${fmtPct(piV, 0)}` },
    ]);
  }
}

function drawRulerMarkers(svg, geo, metrics, cfg) {
  const { x0, span, y, h } = geo;
  const { pAccept, pSingleShot, ciLow, ciHigh, piV } = metrics;
  const midY = y + h / 2;
  const g = svgEl("g", {}, svg);

  if (ciLow !== null && ciHigh !== null) {
    const lx = x0 + Math.min(ciLow, ciHigh) * span;
    const rx = x0 + Math.max(ciLow, ciHigh) * span;
    const ciG = svgEl("g", {}, g);
    svgEl("rect", { x: lx, y: midY - 4, width: Math.max(2, rx - lx), height: 8, rx: 1, fill: COLORS.cobaltSoft }, ciG);
    svgEl("line", { x1: lx, y1: midY, x2: rx, y2: midY, stroke: COLORS.cobalt, "stroke-width": 2 }, ciG);
    svgEl("line", { x1: lx, y1: midY - 7, x2: lx, y2: midY + 7, stroke: COLORS.cobalt, "stroke-width": 1.8 }, ciG);
    svgEl("line", { x1: rx, y1: midY - 7, x2: rx, y2: midY + 7, stroke: COLORS.cobalt, "stroke-width": 1.8 }, ciG);
    addTitle(ciG, `90% CI: ${fmtPct(ciLow)} – ${fmtPct(ciHigh)}`);
  }

  const xPi = piV === null ? null : x0 + piV * span;
  if (xPi !== null) {
    const piG = svgEl("g", {}, g);
    svgEl(
      "line",
      {
        x1: xPi,
        y1: y - 7,
        x2: xPi,
        y2: y + h + 5,
        stroke: cfg.highContrast ? COLORS.ink : COLORS.inkSecondary,
        "stroke-width": 1.4,
        "stroke-dasharray": "4 3",
      },
      piG,
    );
    addTitle(piG, `${cfg.lang === "zh" ? "会议基线录用率" : "Venue base rate"} π(v) = ${fmtPct(piV)}`);
  }

  if (pSingleShot !== null) {
    const xs = x0 + pSingleShot * span;
    const triG = svgEl("g", {}, g);
    svgEl(
      "polygon",
      {
        points: `${xs},${y + h - 4} ${xs - 6},${y + h + 6} ${xs + 6},${y + h + 6}`,
        fill: COLORS.amber,
        stroke: COLORS.surface,
        "stroke-width": 1.2,
      },
      triG,
    );
    addTitle(triG, `${cfg.lang === "zh" ? "单轮审稿概率" : "Single-shot P₁-shot"} = ${fmtPct(pSingleShot)}`);
  }

  const xP = pAccept === null ? null : x0 + pAccept * span;
  if (xP !== null) {
    const pG = svgEl("g", {}, g);
    svgEl("line", { x1: xP, y1: y - 7, x2: xP, y2: y + h + 4, stroke: COLORS.cobalt, "stroke-width": 2.2 }, pG);
    svgEl("circle", { cx: xP, cy: midY, r: 5.5, fill: COLORS.cobalt, stroke: COLORS.surface, "stroke-width": 1.8 }, pG);
    addTitle(pG, `${cfg.lang === "zh" ? "共识录用概率" : "Oracle Consensus P(Accept)"} = ${fmtPct(pAccept)}`);
  }

  drawRulerCallouts(g, geo, { xP, xPi, pAccept, piV }, cfg);
}

function drawRulerLegend(svg, cfg) {
  const y = 120;
  const g = svgEl("g", {}, svg);
  const items = [
    { x: 26, kind: "oracle", parts: [{ text: cfg.lang === "zh" ? "共识 P(Accept)" : "Oracle P(Accept)" }] },
    {
      x: 186,
      kind: "single",
      parts: [
        { text: cfg.lang === "zh" ? "单轮 P" : "Single-shot P" },
        { sub: "1-shot", size: 9.5, after: "" },
      ],
    },
    { x: 356, kind: "ci", parts: [{ text: cfg.lang === "zh" ? "90% 置信区间" : "90% CI span" }] },
    {
      x: 506,
      kind: "base",
      parts: [
        { text: cfg.lang === "zh" ? "会议基线 π" : "Base rate π" },
        { sub: "v", size: 9.5, after: "" },
      ],
    },
  ];
  for (const item of items) {
    if (item.kind === "oracle") {
      svgEl("circle", { cx: item.x + 6, cy: y - 4, r: 4.5, fill: COLORS.cobalt }, g);
    } else if (item.kind === "single") {
      svgEl("polygon", { points: `${item.x + 6},${y - 9} ${item.x + 1},${y + 1} ${item.x + 11},${y + 1}`, fill: COLORS.amber }, g);
    } else if (item.kind === "ci") {
      svgEl("line", { x1: item.x, y1: y - 4, x2: item.x + 14, y2: y - 4, stroke: COLORS.cobalt, "stroke-width": 2 }, g);
      svgEl("line", { x1: item.x, y1: y - 8, x2: item.x, y2: y, stroke: COLORS.cobalt, "stroke-width": 1.6 }, g);
      svgEl("line", { x1: item.x + 14, y1: y - 8, x2: item.x + 14, y2: y, stroke: COLORS.cobalt, "stroke-width": 1.6 }, g);
    } else {
      svgEl(
        "line",
        {
          x1: item.x,
          y1: y - 4,
          x2: item.x + 14,
          y2: y - 4,
          stroke: COLORS.inkSecondary,
          "stroke-width": 1.5,
          "stroke-dasharray": "4 2",
        },
        g,
      );
    }
    const textEl = svgEl(
      "text",
      {
        x: item.x + 20,
        y,
        "font-size": 11.5,
        fill: cfg.highContrast ? COLORS.ink : COLORS.inkSecondary,
      },
      g,
    );
    appendSubLabel(textEl, item.parts);
  }
}

/**
 * 1. Venue-calibrated 5-band probability ruler SVG (`viewBox="0 0 680 132"`).
 */
export function renderCalibrationRuler(container, calibration, opts = {}) {
  const cfg = resolveOpts(opts);
  const cal = calibration && typeof calibration === "object" ? calibration : {};
  const cutoffs = parseCutoffs(cal);
  const pAccept = toFinite(cal.p_accept ?? cal.p_oracle, null);
  const pSingleShot = toFinite(cal.p_single_shot, null);
  const ciLow = toFinite(cal.ci_low ?? cal.oracle_ci_low, null);
  const ciHigh = toFinite(cal.ci_high ?? cal.oracle_ci_high, null);
  const piV = toFinite(cal.venue_accept_rate, null);
  const metrics = {
    pAccept: pAccept === null ? null : clamp(pAccept, 0, 1),
    pSingleShot: pSingleShot === null ? null : clamp(pSingleShot, 0, 1),
    ciLow: ciLow === null ? null : clamp(ciLow, 0, 1),
    ciHigh: ciHigh === null ? null : clamp(ciHigh, 0, 1),
    piV: piV === null ? null : clamp(piV, 0, 1),
    cutoffs,
  };

  const aria =
    cfg.lang === "zh"
      ? `录用概率校准标尺，共识概率 ${fmtPct(metrics.pAccept)}`
      : `Calibration ruler, Oracle P(Accept) ${fmtPct(metrics.pAccept)}`;
  const svg = makeSvg(680, 132, aria);
  const defs = svgEl("defs", {}, svg);
  const geo = { x0: 26, span: 628, y: 39, h: 24, cutoffs };

  drawRulerBands(svg, defs, geo, cfg);
  drawRulerTicks(svg, geo, cfg);
  drawRulerMarkers(svg, geo, metrics, cfg);
  drawRulerLegend(svg, cfg);
  mountSvg(container, svg);
  return { svg, metrics };
}

function extractVhMetrics(payload) {
  const root = payload && typeof payload === "object" ? payload : {};
  const cal = root.calibration && typeof root.calibration === "object" ? root.calibration : root;
  const rk = root.ranking && typeof root.ranking === "object" ? root.ranking : {};
  const dims = rk.dim_percentiles && typeof rk.dim_percentiles === "object" ? rk.dim_percentiles : {};

  let rV = toFinite(cal.value_percentile, null);
  let derived = false;
  if (rV === null) {
    rV = toFinite(dims.novelty, 0.5);
    derived = true;
  }

  let rH = toFinite(cal.credibility_percentile, null);
  if (rH === null) {
    const meth = toFinite(dims.methodology, null);
    const exps = toFinite(dims.experiments, null);
    rH = meth !== null && exps !== null ? 0.5 * (meth + exps) : meth ?? exps ?? 0.5;
    derived = true;
  }

  rV = clamp(rV, 0, 1);
  rH = clamp(rH, 0, 1);
  const rawHarm = toFinite(cal.expected_scientific_contribution ?? cal.u_vh_harm, null);
  const uHarm = rawHarm !== null ? clamp(rawHarm, 0, 1) : (2 * rV * rH) / Math.max(rV + rH, 1e-6);
  const rawGuard = toFinite(cal.toy_guard_factor, null);
  const toyGuard = rawGuard !== null ? clamp(rawGuard, 0, 1) : computeToyGuard(rV, rH);
  const inToyZone = rV < 0.55 && rH - rV > 0.25;
  return { rV, rH, uHarm, toyGuard, inToyZone, derived };
}

function boxHitsCrosshairs(box, map, metrics) {
  const cx = map.sx(metrics.rH);
  const cy = map.sy(metrics.rV);
  const pad = 3;
  const hHits =
    cy >= box.yMin - pad &&
    cy <= box.yMax + pad &&
    box.xMin - pad <= cx &&
    box.xMax + pad >= map.x0;
  const vHits =
    cx >= box.xMin - pad &&
    cx <= box.xMax + pad &&
    box.yMax + pad >= cy &&
    box.yMin - pad <= map.y0 + map.size;
  return hHits || vHits;
}

function pickClearSlot(slots, halfW, halfH, map, metrics) {
  for (const [rh, rv] of slots) {
    const cx = map.sx(rh);
    const cy = map.sy(rv);
    const box = { xMin: cx - halfW, xMax: cx + halfW, yMin: cy - halfH, yMax: cy + halfH };
    if (!boxHitsCrosshairs(box, map, metrics)) return { x: cx, y: cy };
  }
  const [fbRh, fbRv] = slots[0];
  return { x: map.sx(fbRh), y: map.sy(fbRv) };
}

function drawHaloLines(parent, lines, spec) {
  const textEl = svgEl(
    "text",
    {
      x: spec.x,
      y: spec.y,
      "text-anchor": "middle",
      "font-size": 11.5,
      "font-weight": spec.weight ?? 500,
      fill: spec.fill,
      "paint-order": "stroke fill",
      stroke: COLORS.surface,
      "stroke-width": 4,
      "stroke-linejoin": "round",
    },
    parent,
  );
  const startDy = lines.length > 1 ? -((lines.length - 1) * 6.5) : 4;
  lines.forEach((line, idx) => {
    const tspan = svgEl("tspan", { x: spec.x, dy: idx === 0 ? startDy : 13 }, textEl);
    tspan.textContent = line;
  });
  return textEl;
}

function drawVhPlotRegions(svg, defs, map, cfg, metrics = { rV: 0.5, rH: 0.5 }) {
  const { sx, sy, x0, y0, size } = map;
  const border = cfg.highContrast ? COLORS.hcBorder : COLORS.strong;
  const g = svgEl("g", {}, svg);

  svgEl("rect", { x: x0, y: y0, width: size, height: size, fill: COLORS.surface, stroke: border, "stroke-width": cfg.highContrast ? 1.4 : 1 }, g);

  // Subtle quadrant tints (Strong top-right, High-Value/Thin-Evidence top-left)
  svgEl(
    "rect",
    { x: sx(0.55), y: sy(1), width: sx(1) - sx(0.55), height: sy(0.55) - sy(1), fill: "rgba(4, 120, 87, 0.06)" },
    g,
  );
  svgEl(
    "rect",
    { x: sx(0), y: sy(1), width: sx(0.55) - sx(0), height: sy(0.55) - sy(1), fill: "rgba(180, 83, 9, 0.05)" },
    g,
  );

  // Exact Safe-Toy penalty polygon: r_V < 0.55 AND r_H - r_V > 0.25
  // Vertices in (r_H, r_V): (0.25, 0) -> (1.0, 0) -> (1.0, 0.55) -> (0.80, 0.55)
  const polyPts = [
    [0.25, 0],
    [1.0, 0],
    [1.0, 0.55],
    [0.8, 0.55],
  ]
    .map(([rh, rv]) => `${sx(rh).toFixed(1)},${sy(rv).toFixed(1)}`)
    .join(" ");

  const toyG = svgEl("g", {}, g);
  svgEl("polygon", { points: polyPts, fill: COLORS.crimsonSoft, stroke: COLORS.crimson, "stroke-width": 1.2 }, toyG);
  if (cfg.highContrast) {
    const hatchUrl = addHatchPattern(defs, {
      id: nextId("vh-toy-hatch"),
      spacing: 7,
      angle: 45,
      color: COLORS.crimson,
      strokeWidth: 1.3,
      opacity: 0.4,
    });
    svgEl("polygon", { points: polyPts, fill: hatchUrl, stroke: "none" }, toyG);
  }
  addTitle(
    toyG,
    cfg.lang === "zh"
      ? "精致套壳衰减区：rV < 0.55 且 rH − rV > 0.25"
      : "Safe-Toy Guard Zone: rV < 0.55 and rH - rV > 0.25",
  );

  // Reference guides: diagonal parity + dashed 0.55 thresholds
  svgEl(
    "line",
    { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: COLORS.hairline, "stroke-width": 0.9, "stroke-dasharray": "3 3" },
    g,
  );
  svgEl(
    "line",
    { x1: sx(0), y1: sy(0.55), x2: sx(1), y2: sy(0.55), stroke: border, "stroke-width": 0.9, "stroke-dasharray": "4 3" },
    g,
  );
  svgEl(
    "line",
    { x1: sx(0.55), y1: sy(0), x2: sx(0.55), y2: sy(1), stroke: border, "stroke-width": 0.9, "stroke-dasharray": "4 3" },
    g,
  );

  const thinLines = cfg.lang === "zh" ? ["高价值", "弱证据"] : ["High V", "Thin H"];
  const strongLines = cfg.lang === "zh" ? ["强贡献区"] : ["Strong", "Contrib."];
  const toyLines = cfg.lang === "zh" ? ["精致套壳", "衰减区"] : ["Safe-Toy", "Guard"];

  const thinPos = pickClearSlot(
    [
      [0.275, 0.70],
      [0.41, 0.70],
      [0.14, 0.70],
      [0.275, 0.88],
      [0.41, 0.88],
      [0.14, 0.88],
    ],
    20,
    13,
    map,
    metrics,
  );
  const strongPos = pickClearSlot(
    [
      [0.70, 0.72],
      [0.885, 0.70],
      [0.66, 0.72],
      [0.70, 0.84],
      [0.885, 0.84],
      [0.77, 0.65],
    ],
    21,
    13,
    map,
    metrics,
  );
  const toyPos = pickClearSlot(
    [
      [0.64, 0.14],
      [0.74, 0.14],
      [0.86, 0.14],
      [0.84, 0.36],
      [0.60, 0.11],
      [0.88, 0.40],
    ],
    23,
    13,
    map,
    metrics,
  );

  drawHaloLines(g, thinLines, { x: thinPos.x, y: thinPos.y, fill: COLORS.amber, weight: 600 });
  drawHaloLines(g, strongLines, { x: strongPos.x, y: strongPos.y, fill: COLORS.emerald, weight: 600 });
  drawHaloLines(g, toyLines, { x: toyPos.x, y: toyPos.y, fill: COLORS.crimson, weight: 600 });
}

function drawVhAxes(svg, map, cfg) {
  const { sx, sy, x0, y0, size } = map;
  const color = cfg.highContrast ? COLORS.ink : COLORS.inkSecondary;
  const g = svgEl("g", {}, svg);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  for (const t of ticks) {
    const px = sx(t);
    const py = sy(t);
    svgEl("line", { x1: px, y1: y0 + size, x2: px, y2: y0 + size + 4, stroke: color, "stroke-width": 1 }, g);
    svgText(g, t.toFixed(2).replace(/\.00$/, ""), {
      x: px,
      y: y0 + size + 17,
      "text-anchor": "middle",
      "font-size": 11.5,
      fill: color,
      "font-variant-numeric": TABULAR,
    });
    svgEl("line", { x1: x0 - 4, y1: py, x2: x0, y2: py, stroke: color, "stroke-width": 1 }, g);
    svgText(g, t.toFixed(2).replace(/\.00$/, ""), {
      x: x0 - 7,
      y: py + 4,
      "text-anchor": "end",
      "font-size": 11.5,
      fill: color,
      "font-variant-numeric": TABULAR,
    });
  }
  svgText(g, cfg.lang === "zh" ? "可信度分位 rH" : "Credibility Percentile rH", {
    x: x0 + size / 2,
    y: y0 + size + 38,
    "text-anchor": "middle",
    "font-size": 12.5,
    "font-weight": 600,
    fill: COLORS.ink,
  });
  const yLabel = svgText(g, cfg.lang === "zh" ? "科学价值 / 创新分位 rV" : "Value / Novelty Percentile rV", {
    x: 16,
    y: y0 + size / 2,
    "text-anchor": "middle",
    "font-size": 12.5,
    "font-weight": 600,
    fill: COLORS.ink,
    transform: `rotate(-90 16 ${y0 + size / 2})`,
  });
  addTitle(yLabel, "rV = Value / Novelty Percentile");
}

function drawStarReticle(parent, cx, cy, rOuter, rInner) {
  const pts = [];
  for (let i = 0; i < 8; i += 1) {
    const angle = (i * Math.PI) / 4 - Math.PI / 2;
    const rad = i % 2 === 0 ? rOuter : rInner;
    pts.push(`${(cx + Math.cos(angle) * rad).toFixed(2)},${(cy + Math.sin(angle) * rad).toFixed(2)}`);
  }
  return svgEl(
    "polygon",
    { points: pts.join(" "), fill: COLORS.cobalt, stroke: COLORS.surface, "stroke-width": 1.4 },
    parent,
  );
}

function drawVhTelemetry(svg, metrics, cfg) {
  const rx = 290;
  const g = svgEl("g", {}, svg);
  svgEl("line", { x1: rx - 6, y1: 30, x2: rx - 6, y2: 248, stroke: COLORS.hairline, "stroke-width": 1 }, g);

  const rows = [
    { key: "rV", val: metrics.rV.toFixed(2), color: COLORS.ink },
    { key: "rH", val: metrics.rH.toFixed(2), color: COLORS.ink },
    { key: "U_harm", val: metrics.uHarm.toFixed(2), color: COLORS.cobalt },
    { key: "g_toy", val: metrics.toyGuard.toFixed(3), color: metrics.toyGuard < 0.999 ? COLORS.crimson : COLORS.emerald },
  ];

  rows.forEach((row, idx) => {
    const y = 52 + idx * 46;
    svgText(g, row.key, {
      x: rx + 2,
      y,
      "font-size": 11.5,
      fill: COLORS.inkSecondary,
    });
    svgText(g, row.val, {
      x: rx + 2,
      y: y + 18,
      "font-size": 14,
      "font-weight": 700,
      fill: row.color,
      "font-variant-numeric": TABULAR,
    });
  });

  const statusText = metrics.inToyZone
    ? cfg.lang === "zh"
      ? "衰减区"
      : "DAMPED"
    : cfg.lang === "zh"
      ? "正常"
      : "CLEAR";
  svgText(g, statusText, {
    x: rx + 2,
    y: 238,
    "font-size": 11.5,
    "font-weight": 700,
    fill: metrics.inToyZone ? COLORS.crimson : COLORS.emerald,
  });
}

/**
 * 2. V x H Safe-Toy 2D Quadrant SVG (`viewBox="0 0 380 320"`).
 */
export function renderVhQuadrant(container, payload, opts = {}) {
  const cfg = resolveOpts(opts);
  const metrics = extractVhMetrics(payload);
  const aria =
    cfg.lang === "zh"
      ? `价值与可信度象限图，rV=${metrics.rV.toFixed(2)}，rH=${metrics.rH.toFixed(2)}，衰减系数=${metrics.toyGuard.toFixed(3)}`
      : `Value vs Credibility quadrant, rV=${metrics.rV.toFixed(2)}, rH=${metrics.rH.toFixed(2)}, toy guard=${metrics.toyGuard.toFixed(3)}`;

  const svg = makeSvg(380, 320, aria);
  const defs = svgEl("defs", {}, svg);
  const x0 = 58;
  const y0 = 32;
  const size = 214;
  const map = {
    x0,
    y0,
    size,
    sx: (v) => x0 + clamp(v, 0, 1) * size,
    sy: (v) => y0 + size - clamp(v, 0, 1) * size,
  };

  drawVhPlotRegions(svg, defs, map, cfg, metrics);
  drawVhAxes(svg, map, cfg);

  const cx = map.sx(metrics.rH);
  const cy = map.sy(metrics.rV);
  const ptG = svgEl("g", {}, svg);
  svgEl(
    "line",
    { x1: cx, y1: cy, x2: cx, y2: y0 + size, stroke: COLORS.cobalt, "stroke-width": 1, "stroke-dasharray": "3 2", "stroke-opacity": 0.65 },
    ptG,
  );
  svgEl(
    "line",
    { x1: x0, y1: cy, x2: cx, y2: cy, stroke: COLORS.cobalt, "stroke-width": 1, "stroke-dasharray": "3 2", "stroke-opacity": 0.65 },
    ptG,
  );
  if (metrics.inToyZone) {
    svgEl("circle", { cx, cy, r: 12, fill: "none", stroke: COLORS.crimson, "stroke-width": 1.6 }, ptG);
  }
  drawStarReticle(ptG, cx, cy, 8.5, 3.6);
  const tipPrefix = metrics.derived
    ? cfg.lang === "zh"
      ? "[由维度分位推导] "
      : "[Derived from dim percentiles] "
    : "";
  addTitle(
    ptG,
    `${tipPrefix}rV=${metrics.rV.toFixed(3)}, rH=${metrics.rH.toFixed(3)}, U_harm=${metrics.uHarm.toFixed(3)}, g_toy=${metrics.toyGuard.toFixed(4)}`,
  );

  drawVhTelemetry(svg, metrics, cfg);
  mountSvg(container, svg);
  return { svg, metrics };
}

function drawDotPlotHeader(svg, geo, cfg) {
  const { x0, span, yHead } = geo;
  const g = svgEl("g", {}, svg);
  const color = cfg.highContrast ? COLORS.ink : COLORS.inkSecondary;
  svgText(g, cfg.lang === "zh" ? "维度" : "Dimension", { x: 10, y: yHead, "font-size": 11.5, "font-weight": 600, fill: color });
  svgText(g, "0%", { x: x0, y: yHead, "text-anchor": "start", "font-size": 11.5, fill: color, "font-variant-numeric": TABULAR });
  svgText(g, cfg.lang === "zh" ? "50% 中位" : "50% Med.", { x: x0 + span * 0.5, y: yHead, "text-anchor": "middle", "font-size": 11.5, fill: color });
  svgText(g, "100%", { x: x0 + span, y: yHead, "text-anchor": "end", "font-size": 11.5, fill: color, "font-variant-numeric": TABULAR });
  svgText(g, cfg.lang === "zh" ? "分位" : "Pct.", { x: 472, y: yHead, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill: color });
  svgText(g, cfg.lang === "zh" ? "均名" : "Rank", { x: 548, y: yHead, "text-anchor": "end", "font-size": 11.5, "font-weight": 600, fill: color });
  svgEl("line", { x1: 10, y1: yHead + 8, x2: 548, y2: yHead + 8, stroke: COLORS.hairline, "stroke-width": 1 }, g);
}

/**
 * 3. Tufte 6-dimension horizontal dot-plot SVG (`viewBox="0 0 560 250"`).
 */
export function renderDimensionDotPlot(container, ranking, opts = {}) {
  const cfg = resolveOpts(opts);
  const rk = ranking && typeof ranking === "object" ? ranking : {};
  const pcts = rk.dim_percentiles && typeof rk.dim_percentiles === "object" ? rk.dim_percentiles : {};
  const ranks =
    (rk.dim_mean_ranks && typeof rk.dim_mean_ranks === "object" && rk.dim_mean_ranks) ||
    (rk.mean_ranks && typeof rk.mean_ranks === "object" && rk.mean_ranks) ||
    (rk.candidate_mean_ranks && typeof rk.candidate_mean_ranks === "object" && rk.candidate_mean_ranks) ||
    {};
  const kRefs = Math.max(1, Math.round(toFinite(rk.k_refs ?? rk.num_peers ?? rk.k, 10)));

  const svg = makeSvg(
    560,
    250,
    cfg.lang === "zh" ? "六维度同行百分位点图" : "Six-dimension peer-anchored percentile dot plot",
  );
  const defs = svgEl("defs", {}, svg);
  const geo = { x0: 120, span: 298, yHead: 22 };
  drawDotPlotHeader(svg, geo, cfg);

  const medX = geo.x0 + geo.span * 0.5;
  svgEl(
    "line",
    {
      x1: medX,
      y1: 36,
      x2: medX,
      y2: 234,
      stroke: cfg.highContrast ? COLORS.hcBorder : COLORS.strong,
      "stroke-width": 1,
      "stroke-dasharray": "3 3",
    },
    svg,
  );

  const rowsOut = [];
  const rowYs = [52, 84, 116, 148, 180, 222];
  svgEl("line", { x1: 10, y1: 198, x2: 548, y2: 198, stroke: COLORS.hairline, "stroke-width": 1 }, svg);

  DIM_SPECS.forEach((dim, idx) => {
    const ry = rowYs[idx];
    const pVal = toFinite(pcts[dim.key], null);
    const rVal = toFinite(ranks[dim.key], null);
    const clampedP = pVal === null ? null : clamp(pVal, 0, 1);
    rowsOut.push({ key: dim.key, percentile: clampedP, meanRank: rVal });

    const rowG = svgEl("g", {}, svg);
    svgText(rowG, labelOf(dim, cfg.lang), {
      x: 10,
      y: ry + 4,
      "font-size": 12.5,
      "font-weight": dim.isSummary ? 700 : 500,
      fill: COLORS.ink,
    });
    svgEl(
      "line",
      { x1: geo.x0, y1: ry, x2: geo.x0 + geo.span, y2: ry, stroke: COLORS.hairline, "stroke-width": dim.isSummary ? 1.5 : 1 },
      rowG,
    );
    svgEl("line", { x1: geo.x0, y1: ry - 4, x2: geo.x0, y2: ry + 4, stroke: COLORS.strong, "stroke-width": 1 }, rowG);
    svgEl(
      "line",
      { x1: geo.x0 + geo.span, y1: ry - 4, x2: geo.x0 + geo.span, y2: ry + 4, stroke: COLORS.strong, "stroke-width": 1 },
      rowG,
    );

    if (clampedP !== null) {
      const cx = geo.x0 + clampedP * geo.span;
      const sx = Math.min(medX, cx);
      const sw = Math.abs(cx - medX);
      const above = clampedP >= 0.5;
      const tone = above ? COLORS.emerald : clampedP < 0.3 ? COLORS.crimson : COLORS.amber;
      const fill = above ? "rgba(4, 120, 87, 0.22)" : clampedP < 0.3 ? "rgba(190, 18, 60, 0.20)" : "rgba(180, 83, 9, 0.22)";
      if (sw > 0.5) {
        svgEl("rect", { x: sx, y: ry - 3.5, width: sw, height: 7, fill }, rowG);
        if (cfg.highContrast) {
          const hatchUrl = addHatchPattern(defs, {
            id: nextId("dp-hatch"),
            spacing: 5,
            angle: 45,
            color: tone,
            strokeWidth: 1.1,
            opacity: 0.45,
          });
          svgEl("rect", { x: sx, y: ry - 3.5, width: sw, height: 7, fill: hatchUrl }, rowG);
        }
      }
      svgEl(
        "circle",
        {
          cx,
          cy: ry,
          r: dim.isSummary ? 6.5 : 5,
          fill: COLORS.cobalt,
          stroke: COLORS.surface,
          "stroke-width": 1.6,
        },
        rowG,
      );
      addTitle(
        rowG,
        `${labelOf(dim, cfg.lang)}: ${fmtPct(clampedP, 1)}${rVal !== null ? ` (#${rVal.toFixed(1)} / ${kRefs + 1})` : ""}`,
      );
    }

    svgText(rowG, clampedP === null ? "N/A" : fmtPct(clampedP, 0), {
      x: 472,
      y: ry + 4,
      "text-anchor": "end",
      "font-size": 12.5,
      "font-weight": dim.isSummary ? 700 : 500,
      fill: COLORS.ink,
      "font-variant-numeric": TABULAR,
    });
    svgText(rowG, rVal === null ? "N/A" : `#${rVal.toFixed(1)}/${kRefs + 1}`, {
      x: 548,
      y: ry + 4,
      "text-anchor": "end",
      "font-size": 12,
      fill: cfg.highContrast ? COLORS.ink : COLORS.inkSecondary,
      "font-variant-numeric": TABULAR,
    });
  });

  mountSvg(container, svg);
  return { svg, metrics: { kRefs, rows: rowsOut } };
}

function normalizeStageMap(stages) {
  const map = new Map();
  if (Array.isArray(stages)) {
    for (const item of stages) {
      if (!item || typeof item !== "object") continue;
      const id = String(item.id ?? item.stage ?? "").trim();
      if (id) map.set(id, item);
    }
    return map;
  }
  if (stages && typeof stages === "object") {
    for (const [id, val] of Object.entries(stages)) {
      if (typeof val === "string") map.set(id, { id, state: val });
      else if (val && typeof val === "object") map.set(id, { id, ...val });
    }
  }
  return map;
}

function dagStyleFor(state, highContrast) {
  if (state === "running") {
    return { fill: COLORS.cobaltBg, stroke: COLORS.cobalt, strokeWidth: 1.8, dash: null, text: COLORS.cobalt };
  }
  if (state === "completed") {
    return { fill: COLORS.emeraldSoft, stroke: COLORS.emerald, strokeWidth: 1.3, dash: null, text: COLORS.emerald };
  }
  if (state === "skipped") {
    return { fill: COLORS.canvas, stroke: COLORS.strong, strokeWidth: 1.1, dash: "4 3", text: COLORS.inkSecondary };
  }
  if (state === "failed" || state === "cancelled") {
    return { fill: COLORS.crimsonSoft, stroke: COLORS.crimson, strokeWidth: 1.5, dash: null, text: COLORS.crimson };
  }
  return {
    fill: COLORS.surface,
    stroke: highContrast ? COLORS.hcBorder : COLORS.hairline,
    strokeWidth: highContrast ? 1.3 : 1,
    dash: null,
    text: COLORS.inkSecondary,
  };
}

function drawDagArrowMarker(defs, id, color) {
  const marker = svgEl(
    "marker",
    { id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 6, markerHeight: 6, orient: "auto" },
    defs,
  );
  svgEl("path", { d: "M 0 1 L 7 4 L 0 7 z", fill: color }, marker);
  return `url(#${id})`;
}

function drawDagBadgeGlyph(parent, x, y, state) {
  if (state === "completed") {
    svgEl(
      "path",
      {
        d: `M ${x} ${y + 3.5} L ${x + 3} ${y + 6.5} L ${x + 8} ${y + 0.5}`,
        fill: "none",
        stroke: COLORS.emerald,
        "stroke-width": 1.7,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      },
      parent,
    );
  } else if (state === "failed" || state === "cancelled") {
    svgEl("line", { x1: x + 1, y1: y + 1, x2: x + 7, y2: y + 7, stroke: COLORS.crimson, "stroke-width": 1.6 }, parent);
    svgEl("line", { x1: x + 7, y1: y + 1, x2: x + 1, y2: y + 7, stroke: COLORS.crimson, "stroke-width": 1.6 }, parent);
  }
}

function drawDagNode(parent, node, info, cfg) {
  const state = STATE_LABELS[info?.state] ? info.state : "pending";
  const st = dagStyleFor(state, cfg.highContrast);
  const g = svgEl("g", {}, parent);

  if (state === "running") {
    const ring = svgEl(
      "rect",
      {
        x: node.x - 3,
        y: node.y - 3,
        width: node.w + 6,
        height: node.h + 6,
        rx: 5,
        fill: "none",
        stroke: COLORS.cobalt,
        "stroke-width": 1.4,
        "stroke-opacity": 0.45,
      },
      g,
    );
    if (!cfg.lowPower) {
      svgEl(
        "animate",
        {
          attributeName: "stroke-opacity",
          values: "0.75;0.18;0.75",
          dur: "1.8s",
          repeatCount: "indefinite",
        },
        ring,
      );
    }
  }

  svgEl(
    "rect",
    {
      x: node.x,
      y: node.y,
      width: node.w,
      height: node.h,
      rx: 3,
      fill: st.fill,
      stroke: st.stroke,
      "stroke-width": st.strokeWidth,
      "stroke-dasharray": st.dash,
    },
    g,
  );
  drawDagBadgeGlyph(g, node.x + node.w - 14, node.y + 6, state);

  svgText(g, labelOf(node, cfg.lang), {
    x: node.x + node.w / 2,
    y: node.y + 22,
    "text-anchor": "middle",
    "font-size": 11.5,
    "font-weight": state === "running" ? 700 : 600,
    fill: state === "skipped" ? COLORS.inkSecondary : COLORS.ink,
  });

  const completed = toFinite(info?.completed, null);
  const total = toFinite(info?.total, null);
  const sub =
    completed !== null && total !== null && total > 0
      ? `${Math.round(completed)}/${Math.round(total)}`
      : completed !== null && completed > 0
        ? `${Math.round(completed)}`
        : labelOf(STATE_LABELS[state], cfg.lang);
  svgText(g, sub, {
    x: node.x + node.w / 2,
    y: node.y + 39,
    "text-anchor": "middle",
    "font-size": 11.5,
    "font-weight": 500,
    fill: st.text,
    "font-variant-numeric": TABULAR,
  });

  const msg = info?.message ? `: ${info.message}` : "";
  addTitle(g, `${labelOf(node, cfg.lang)} (${state})${sub ? ` [${sub}]` : ""}${msg}`);
  return state;
}

/**
 * 4. Compact 2-row FigGenie-style 12-stage pipeline DAG (`viewBox="0 0 680 184"`).
 */
export function renderPipelineDag(container, stages, opts = {}) {
  const cfg = resolveOpts(opts);
  const stageMap = normalizeStageMap(stages);
  const svg = makeSvg(
    680,
    184,
    cfg.lang === "zh" ? "12 阶段盲审流水线流程图" : "12-stage blind evaluation pipeline DAG",
  );
  const defs = svgEl("defs", {}, svg);
  const arrowMuted = drawDagArrowMarker(defs, nextId("dag-arr-m"), COLORS.strong);
  const arrowDone = drawDagArrowMarker(defs, nextId("dag-arr-d"), COLORS.emerald);
  const arrowRun = drawDagArrowMarker(defs, nextId("dag-arr-r"), COLORS.cobalt);

  const w = 94;
  const h = 50;
  const gap = 18;
  const x0 = 13;
  const row1Y = 22;
  const row2Y = 112;

  const nodes1 = DAG_ROW_1.map((item, i) => ({ ...item, x: x0 + i * (w + gap), y: row1Y, w, h }));
  const nodes2 = DAG_ROW_2.map((item, i) => ({ ...item, x: x0 + i * (w + gap), y: row2Y, w, h }));

  const edgeStyle = (srcId, dstId) => {
    const s = stageMap.get(srcId)?.state;
    const d = stageMap.get(dstId)?.state;
    if (d === "running") return { color: COLORS.cobalt, marker: arrowRun, width: 1.5 };
    if (s === "completed") return { color: COLORS.emerald, marker: arrowDone, width: 1.3 };
    return { color: COLORS.strong, marker: arrowMuted, width: 1.1 };
  };

  const edgeG = svgEl("g", {}, svg);
  for (let i = 0; i < 5; i += 1) {
    const a1 = nodes1[i];
    const b1 = nodes1[i + 1];
    const es1 = edgeStyle(a1.id, b1.id);
    svgEl(
      "line",
      { x1: a1.x + w, y1: row1Y + h / 2, x2: b1.x - 1, y2: row1Y + h / 2, stroke: es1.color, "stroke-width": es1.width, "marker-end": es1.marker },
      edgeG,
    );
    const a2 = nodes2[i];
    const b2 = nodes2[i + 1];
    const es2 = edgeStyle(a2.id, b2.id);
    svgEl(
      "line",
      { x1: a2.x + w, y1: row2Y + h / 2, x2: b2.x - 1, y2: row2Y + h / 2, stroke: es2.color, "stroke-width": es2.width, "marker-end": es2.marker },
      edgeG,
    );
  }

  // Orthogonal step-down bus from sanity -> stage_c1
  const busStart = nodes1[5];
  const busEnd = nodes2[0];
  const busStyle = edgeStyle(busStart.id, busEnd.id);
  const midBusY = 92;
  svgEl(
    "path",
    {
      d: `M ${busStart.x + w / 2} ${row1Y + h} L ${busStart.x + w / 2} ${midBusY} L ${busEnd.x + w / 2} ${midBusY} L ${busEnd.x + w / 2} ${row2Y - 1}`,
      fill: "none",
      stroke: busStyle.color,
      "stroke-width": busStyle.width,
      "marker-end": busStyle.marker,
    },
    edgeG,
  );

  const counts = { pending: 0, running: 0, completed: 0, skipped: 0, failed: 0, cancelled: 0 };
  const nodeG = svgEl("g", {}, svg);
  for (const node of [...nodes1, ...nodes2]) {
    const state = drawDagNode(nodeG, node, stageMap.get(node.id) ?? null, cfg);
    counts[state] += 1;
  }

  mountSvg(container, svg);
  return { svg, metrics: { total: 12, counts } };
}

function classifySealStatus(audit) {
  if (!audit || typeof audit !== "object") return "verified";
  const label = String(audit.status_label ?? audit.status ?? "");
  if (audit.page_limit_rejected === true || audit.will_reject === true || /reject/i.test(label)) {
    return "reject";
  }
  if (
    audit.compliant === false ||
    Boolean(audit.override_reason) ||
    /override|non[- ]?standard|weak/i.test(label)
  ) {
    return "override";
  }
  return "verified";
}

function buildGuillochePath(cx, cy, baseR, amp) {
  const lobes = 12;
  const steps = 144;
  const parts = [];
  for (let i = 0; i <= steps; i += 1) {
    const theta = (i / steps) * Math.PI * 2;
    const r = baseR + amp * Math.sin(lobes * theta);
    const px = cx + r * Math.cos(theta);
    const py = cy + r * Math.sin(theta);
    parts.push(`${i === 0 ? "M" : "L"}${px.toFixed(2)},${py.toFixed(2)}`);
  }
  parts.push("Z");
  return parts.join(" ");
}

function drawSealGlyph(parent, cx, cy, status, color) {
  if (status === "verified") {
    svgEl(
      "path",
      {
        d: `M ${cx - 10} ${cy + 1} L ${cx - 3} ${cy + 8} L ${cx + 11} ${cy - 7}`,
        fill: "none",
        stroke: color,
        "stroke-width": 3,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      },
      parent,
    );
  } else if (status === "override") {
    svgEl("line", { x1: cx, y1: cy - 9, x2: cx, y2: cy + 3, stroke: color, "stroke-width": 3, "stroke-linecap": "round" }, parent);
    svgEl("circle", { cx, cy: cy + 8.5, r: 1.9, fill: color }, parent);
  } else {
    svgEl("line", { x1: cx - 8, y1: cy - 8, x2: cx + 8, y2: cy + 8, stroke: color, "stroke-width": 3, "stroke-linecap": "round" }, parent);
    svgEl("line", { x1: cx + 8, y1: cy - 8, x2: cx - 8, y2: cy + 8, stroke: color, "stroke-width": 3, "stroke-linecap": "round" }, parent);
  }
}

/**
 * 5. Archival vector guilloché verification seal SVG (`viewBox="0 0 112 112"`).
 */
export function renderProtocolSeal(container, audit, opts = {}) {
  const cfg = resolveOpts(opts);
  const status = classifySealStatus(audit);
  const pal = SEAL_PALETTE[status];
  const svg = makeSvg(112, 112, cfg.lang === "zh" ? pal.ariaZh : pal.ariaEn);

  const cx = 56;
  const cy = 56;
  const g = svgEl("g", {}, svg);
  svgEl("circle", { cx, cy, r: 52, fill: pal.bg, stroke: pal.color, "stroke-width": cfg.highContrast ? 1.9 : 1.4 }, g);
  svgEl(
    "path",
    {
      d: buildGuillochePath(cx, cy, 44.5, 3.2),
      fill: "none",
      stroke: pal.color,
      "stroke-width": 0.9,
      "stroke-opacity": cfg.highContrast ? 0.9 : 0.65,
    },
    g,
  );
  svgEl("circle", { cx, cy, r: 36, fill: COLORS.surface, stroke: pal.color, "stroke-width": 1.1 }, g);

  drawSealGlyph(g, cx, cy - 10, status, pal.color);

  svgText(g, cfg.lang === "zh" ? pal.zh : pal.en, {
    x: cx,
    y: 72,
    "text-anchor": "middle",
    "font-family": FONT_SERIF,
    "font-size": 11.5,
    "font-weight": 700,
    "letter-spacing": "0.02em",
    fill: pal.color,
  });

  const detail =
    (audit && typeof audit === "object" && (audit.override_reason || audit.status_label)) ||
    (cfg.lang === "zh" ? pal.ariaZh : pal.ariaEn);
  addTitle(g, String(detail));
  mountSvg(container, svg);
  return { svg, metrics: { status } };
}
