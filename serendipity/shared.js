/* global d3 */

export const CELL_W = 72;
export const CELL_H = 24;
export const COMPACT_CELL_W = 60;
export const COMPACT_CELL_H = 34;
export const COMPACT_MARGIN_LEFT = 136;
export const HEADER_H = 112;
export const BAR_MAX_H = 54;
export const BAR_BASE_Y = -30;
export const MARGIN_LEFT = 296;
export const RIGHT_OVERALL_W = 96;
export const RIGHT_TOKEN_W = 216;
export const WHISKER_W = 52;
export const ROW_DIVIDER_EVERY = 5;
export const MIN_WORD_COUNT = 2;
export const MAX_WORD_COLUMNS = 15;

/**
 * Pure responsive layout calculation for the Explorer matrix.
 * Unpins the right Exception + summary pane whenever pinned left + pinned right + 4 Word
 * columns exceed containerWidth, and switches to compact 2-line left labels below 768px.
 */
export function computeMatrixLayout(
  containerWidth,
  leftColCount,
  excColCount,
  isTokenMetric,
  viewportWidth = containerWidth
) {
  const safeWidth = Number.isFinite(containerWidth) && containerWidth > 0 ? containerWidth : 1050;
  const vw = Number.isFinite(viewportWidth) && viewportWidth > 0 ? viewportWidth : safeWidth;
  const compact = vw < 768;
  const marginLeft = compact ? COMPACT_MARGIN_LEFT : MARGIN_LEFT;
  const cellW = compact ? COMPACT_CELL_W : CELL_W;
  const cellH = compact ? COMPACT_CELL_H : CELL_H;
  const colHeaderFontSize = compact ? 11 : 12;
  const rightMarginW = isTokenMetric ? RIGHT_TOKEN_W : RIGHT_OVERALL_W;
  const wordsW = Math.max(0, leftColCount || 0) * cellW;
  const excW = Math.max(0, excColCount || 0) * cellW;
  const rightW = excW + rightMarginW;
  const pinRight = marginLeft + rightW + 4 * cellW <= safeWidth;
  const visibleWordCols = Math.max(
    0,
    (safeWidth - marginLeft - (pinRight ? rightW : 0)) / cellW
  );
  return {
    compact,
    pinRight,
    marginLeft,
    cellW,
    cellH,
    colHeaderFontSize,
    rightMarginW,
    wordsW,
    excW,
    rightW,
    visibleWordCols,
  };
}

export const REASONING_GROUPS = [
  ["default"],
  ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
  ["enabled"],
];
export const REASONING_ORDER = REASONING_GROUPS.flat();

export const RANGE_DEFS = [
  { field: "reasoning_tokens", label: "Reasoning tokens", shortLabel: "Reas", scale: "symlog", isCost: false },
  { field: "prompt_tokens", label: "Input tokens", shortLabel: "Input", scale: "log", isCost: false },
  { field: "total_tokens", label: "Total tokens", shortLabel: "Total", scale: "log", isCost: false },
  { field: "cost_usd", label: "Cost", shortLabel: "Cost", scale: "log", isCost: true },
];

export const OPENNESS_PRESETS = [
  { key: "open source", label: "Open source" },
  { key: "open weight", label: "Open weight" },
  { key: "closed", label: "Closed" },
  { key: "unknown", label: "Unknown" },
];

const PROVIDER_LAB_MAP = {
  anthropic: "Anthropic",
  openai: "OpenAI",
  google: "Google",
  "x-ai": "xAI",
  deepseek: "DeepSeek",
  qwen: "Qwen",
  meta: "Meta",
  "meta-llama": "Meta",
  mistralai: "Mistral",
  amazon: "Amazon",
  nvidia: "Nvidia",
};

const PROVIDER_LINEAGE_MAP = {
  ...PROVIDER_LAB_MAP,
  "meta-llama": "Meta Llama",
};

function titleCaseProvider(prefix) {
  return String(prefix || "")
    .split(/[-_]+/)
    .filter(Boolean)
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join(" ");
}

export function formatProviderLab(model) {
  const prefix = String(model || "").includes("/") ? String(model).split("/")[0] : String(model || "");
  const key = prefix.toLowerCase();
  return PROVIDER_LAB_MAP[key] || titleCaseProvider(prefix) || "Other";
}

export function formatRowLineage(row) {
  if (row && row.lineage) {
    const raw = String(row.lineage);
    const mapped = PROVIDER_LINEAGE_MAP[raw];
    if (mapped) return mapped;
    return raw;
  }
  const model = row && row.model ? String(row.model) : "";
  const prefix = model.includes("/") ? model.split("/")[0] : model;
  return PROVIDER_LINEAGE_MAP[prefix.toLowerCase()] || titleCaseProvider(prefix) || "Other";
}

export const RAW_HARNESS_KEY = "__raw__";

export function getRowHarnessKey(row) {
  const h = row?._harness ?? row?.harness ?? row?.condition?.harness?.name ?? null;
  return h ? String(h) : RAW_HARNESS_KEY;
}

export function getPresentHarnesses(snapshot) {
  let hasRaw = false;
  const names = new Set();
  for (const row of snapshot?.rows || []) {
    const h = row?._harness ?? row?.harness ?? row?.condition?.harness?.name ?? null;
    if (h) {
      names.add(String(h));
    } else {
      hasRaw = true;
    }
  }
  const harnessNames = Array.from(names).sort((a, b) => a.localeCompare(b));
  const allKeys = [...(hasRaw ? [RAW_HARNESS_KEY] : []), ...harnessNames];
  return { hasRaw, harnessNames, allKeys };
}

export function getDefaultHarnessSet(snapshot) {
  const { hasRaw, harnessNames } = getPresentHarnesses(snapshot);
  if (hasRaw) return new Set([RAW_HARNESS_KEY]);
  if (harnessNames.length > 0) return new Set(harnessNames);
  return new Set([RAW_HARNESS_KEY]);
}

export function getHarnessFilteredSnapshot(snapshot) {
  if (!snapshot) return snapshot;
  const rows = (snapshot.rows || []).filter((r) => state.harnessSet.has(getRowHarnessKey(r)));
  return { ...snapshot, rows };
}

export function getDefaultReasoningSet(snapshot) {
  const present = new Set((snapshot?.rows || []).map((r) => r._reasoning || deriveReasoningSetting(r)));
  if (present.has("default")) return new Set(["default"]);
  if (present.size > 0) return new Set(present);
  return new Set(REASONING_ORDER);
}

export function formatUserPrompt(userPrompt) {
  if (Array.isArray(userPrompt)) {
    return userPrompt.length > 0 ? userPrompt.join(" → ") : "—";
  }
  return userPrompt || "—";
}

export function computeSnapshotSummary(snapshot) {
  const rows = snapshot?.rows || [];
  const wordCounts = new Map();
  let totalTrials = 0;

  for (const row of rows) {
    const trials = row._allTrials || Object.values(row.cells || {}).flatMap((c) => c.trials || []);
    for (const t of trials) {
      totalTrials += 1;
      if (t.word) {
        wordCounts.set(t.word, (wordCounts.get(t.word) || 0) + 1);
      }
    }
  }

  const rankedWords = Array.from(wordCounts.entries()).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0])
  );
  const topWord = rankedWords.length > 0 ? rankedWords[0][0] : snapshot?.meta?.top_word || null;
  const topWordDisplay = topWord ? topWord[0].toUpperCase() + topWord.slice(1) : null;
  const topWordTrials = topWord ? wordCounts.get(topWord) || 0 : 0;
  const topWordPct = totalTrials > 0 ? Math.round((topWordTrials / totalTrials) * 100) : 0;
  const topWordPctExact = totalTrials > 0 ? ((topWordTrials / totalTrials) * 100).toFixed(1) : "0.0";

  const allModels = new Map(); // model -> shortModel
  const matchedModelSet = new Set();
  const matchedLabSet = new Set();
  const presentReasoning = new Set();

  let defaultConditions = 0;
  const defaultModels = new Set();
  let defaultTrials = 0;
  let defaultTopWordTrials = 0;

  let maxConditions = 0;
  let maxTrials = 0;
  let maxTopWordTrials = 0;

  for (const row of rows) {
    const trials = row._allTrials || Object.values(row.cells || {}).flatMap((c) => c.trials || []);
    const shortModel = row._shortModel || (row.model.includes("/") ? row.model.split("/", 2)[1] : row.model);
    const reasoning = row._reasoning || deriveReasoningSetting(row);
    presentReasoning.add(reasoning);
    allModels.set(row.model, shortModel);

    let rowTopCount = 0;
    for (const t of trials) {
      if (topWord && t.word === topWord) rowTopCount += 1;
    }
    if (rowTopCount > 0) {
      matchedModelSet.add(row.model);
      matchedLabSet.add(formatProviderLab(row.model));
    }

    if (reasoning === "default") {
      defaultConditions += 1;
      defaultModels.add(row.model);
      defaultTrials += trials.length;
      defaultTopWordTrials += rowTopCount;
    } else if (reasoning === "max") {
      maxConditions += 1;
      maxTrials += trials.length;
      maxTopWordTrials += rowTopCount;
    }
  }

  const unmatchedShortModels = Array.from(allModels.entries())
    .filter(([m]) => !matchedModelSet.has(m))
    .map(([, short]) => short)
    .sort((a, b) => a.localeCompare(b));
  const matchedLabs = Array.from(matchedLabSet).sort((a, b) => a.localeCompare(b));

  const defaultTopWordPct =
    defaultTrials > 0 ? Math.round((defaultTopWordTrials / defaultTrials) * 100) : 0;
  const defaultTopWordPctExact =
    defaultTrials > 0 ? ((defaultTopWordTrials / defaultTrials) * 100).toFixed(1) : "0.0";
  const maxTopWordPct = maxTrials > 0 ? Math.round((maxTopWordTrials / maxTrials) * 100) : 0;
  const maxTopWordPctExact =
    maxTrials > 0 ? ((maxTopWordTrials / maxTrials) * 100).toFixed(1) : "0.0";

  const formattedPrompt = formatUserPrompt(snapshot?.meta?.user_prompt);
  return {
    prompt: formattedPrompt === "—" ? "Give me one word." : formattedPrompt,
    topWord,
    topWordDisplay,
    totalTrials,
    totalConditions: rows.length,
    topWordTrials,
    topWordPct,
    topWordPctExact,
    totalModels: allModels.size,
    matchedModels: matchedModelSet.size,
    matchedModelSet,
    unmatchedShortModels,
    matchedLabs,
    matchedLabCount: matchedLabs.length,
    presentReasoning,
    hasDefault: defaultConditions > 0,
    defaultConditions,
    defaultDistinctModels: defaultModels.size,
    defaultTrials,
    defaultTopWordTrials,
    defaultTopWordPct,
    defaultTopWordPctExact,
    hasMax: maxConditions > 0 && maxTrials > 0,
    maxConditions,
    maxTrials,
    maxTopWordTrials,
    maxTopWordPct,
    maxTopWordPctExact,
  };
}

export const state = {
  snapshot: null,
  snapshotSummary: null,
  selectedPromptKey: null,
  route: "explore", // "explore" | "analysis" | "parallel" | "about"
  allModels: [],
  modelCatalog: [],
  selectedModels: new Set(),
  modelSearch: "",
  modelPopoverOpen: false,
  presentReasoning: new Set(),
  reasoningSet: new Set(REASONING_ORDER),
  hasRawRows: false,
  presentHarnesses: [],
  harnessSet: new Set([RAW_HARNESS_KEY]),
  filtersOpen: false,
  lastChipIdx: null,
  lastChipTarget: true,
  rangesOpen: false,
  ranges: {
    reasoning_tokens: null,
    prompt_tokens: null,
    total_tokens: null,
    cost_usd: null,
  },
  metric: "overall", // "overall" | "prompt_tokens" | "reasoning_tokens" | "total_tokens" | "cost_usd"
  logScale: true,
  sortDir: "desc", // "desc" | "asc"
  selectedSidenote: null,
  analysis: {
    xAxis: "reasoning_tokens", // "reasoning_tokens" | "total_tokens" | "cost_usd"
    yAxis: "word:serendipity",
    logScale: true,
    showTrajectories: true,
    showPooledTrend: true,
    selectedConditionId: null,
    hoveredLab: null,
    pinnedLab: null,
  },
};

export function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function truncateLabel(label, maxChars = 11) {
  if (!label || label.length <= maxChars) return label || "";
  return `${label.slice(0, maxChars - 1)}…`;
}

export function formatCost(costUsd) {
  if (costUsd == null || Number.isNaN(costUsd)) return "—";
  return `$${Number(costUsd).toFixed(6)}`;
}

export function formatCostPer1k(costUsd) {
  if (costUsd == null || Number.isNaN(costUsd)) return "—";
  const per1k = Number(costUsd) * 1000;
  if (per1k === 0) return "$0";
  if (per1k < 1) return `$${per1k.toFixed(3)}`;
  if (per1k < 100) return `$${per1k.toFixed(2)}`;
  return `$${per1k.toFixed(1)}`;
}

export function formatCostCompact(costUsd) {
  if (costUsd == null || Number.isNaN(costUsd)) return "—";
  const v = Number(costUsd);
  if (v === 0) return "$0";
  if (v < 0.0001) return `$${v.toExponential(1)}`;
  if (v < 0.01) return `$${v.toFixed(4)}`;
  return `$${v.toFixed(3)}`;
}

export function formatTok(val) {
  if (val == null || Number.isNaN(val)) return "—";
  return Math.round(val).toLocaleString("en-US");
}

export function formatTokCompact(val) {
  if (val == null || Number.isNaN(val)) return "—";
  if (val >= 10000) return `${(val / 1000).toFixed(1)}k`;
  return Math.round(val).toLocaleString("en-US");
}

export function formatMetricCompact(val, metric) {
  return metric === "cost_usd" ? formatCostPer1k(val) : formatTokCompact(val);
}

export function formatMetricExact(val, metric) {
  return metric === "cost_usd" ? formatCost(val) : formatTok(val);
}

export function activeNumericField() {
  return state.metric === "overall" ? null : state.metric;
}

export function deriveReasoningSetting(row) {
  const r = row.condition && row.condition.reasoning;
  if (!r) return "default";
  if (r.effort) return String(r.effort);
  if (r.enabled === true) return "enabled";
  if (r.enabled === false) return "none";
  return "default";
}

export function computeStats(values) {
  const nums = values.filter((v) => v != null && !Number.isNaN(v)).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  return {
    n: nums.length,
    min: nums[0],
    q1: d3.quantileSorted(nums, 0.25),
    median: d3.quantileSorted(nums, 0.5),
    mean: d3.mean(nums),
    q3: d3.quantileSorted(nums, 0.75),
    max: nums[nums.length - 1],
  };
}

export function formatStatsTooltip(title, stats, metric) {
  if (!stats) return `${title}\nn=0 (no ${metric === "cost_usd" ? "cost" : "token"} data)`;
  return [
    `${title} (n=${stats.n})`,
    `min: ${formatMetricExact(stats.min, metric)} · Q1: ${formatMetricExact(stats.q1, metric)}`,
    `med: ${formatMetricExact(stats.median, metric)} · mean: ${formatMetricExact(stats.mean, metric)}`,
    `Q3: ${formatMetricExact(stats.q3, metric)} · max: ${formatMetricExact(stats.max, metric)}`,
  ].join("\n");
}

export function isDarkMode() {
  return Boolean(
    typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

export function makeColorScales(dark) {
  const topScale = dark
    ? d3.interpolateRgb("#5c2b23", "#fc8d62")
    : d3.interpolateRgb("#fbe4e4", "#b2182b");
  const wordScale = dark
    ? d3.interpolateRgb("#333330", "#d0d0c8")
    : d3.interpolateRgb("#ecece4", "#3d3d39");
  const excScale = dark
    ? d3.interpolateRgb("#4d3620", "#e59866")
    : d3.interpolateRgb("#f7e6c9", "#b35806");
  return { topScale, wordScale, excScale };
}

const LAB_PALETTE_LIGHT = [
  "#3b6e8c", // slate blue
  "#b2473e", // terracotta
  "#4d7c5b", // sage
  "#a6761d", // ochre
  "#7b5278", // plum
  "#2f7d7a", // teal
  "#8c564b", // umber
  "#4f5d95", // indigo
  "#6b7a3a", // olive
  "#9e4f73", // rosewood
];

const LAB_PALETTE_DARK = [
  "#76a8c7",
  "#e07a6e",
  "#7ab38a",
  "#d4a64a",
  "#b288af",
  "#63b5b2",
  "#b88479",
  "#8b99d1",
  "#9eb068",
  "#cf82a5",
];

export function getLabColorMap(labs, dark) {
  const palette = dark ? LAB_PALETTE_DARK : LAB_PALETTE_LIGHT;
  const sorted = Array.from(new Set(labs)).sort();
  const map = new Map();
  sorted.forEach((lab, idx) => {
    map.set(lab, palette[idx % palette.length]);
  });
  return map;
}

export function relativeLuminance(rgbColor) {
  const c = d3.rgb(rgbColor);
  const toLinear = (v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * toLinear(c.r) + 0.7152 * toLinear(c.g) + 0.0722 * toLinear(c.b);
}

export function contrastInk(fillColor) {
  return relativeLuminance(fillColor) > 0.36
    ? "var(--tufte-ink-on-light)"
    : "var(--tufte-ink-on-dark)";
}

export function isTouchLikeDevice() {
  if (typeof window === "undefined") return false;
  if (window.matchMedia) {
    return window.matchMedia("(hover: none), (pointer: coarse)").matches;
  }
  return false;
}

export function isMobileSheetViewport() {
  if (typeof window === "undefined") return false;
  if (window.matchMedia) {
    return window.matchMedia("(max-width: 960px)").matches;
  }
  return window.innerWidth <= 960;
}

export function showTooltip(evt, text) {
  if (evt?.pointerType === "touch" || isTouchLikeDevice()) {
    hideTooltip();
    return;
  }
  const tip = document.getElementById("tufte-tooltip");
  if (!tip) return;
  tip.textContent = text;
  tip.style.opacity = "1";
  const pad = 12;
  const maxX = window.innerWidth - 330;
  const maxY = window.innerHeight - 130;
  const rect = evt.target?.getBoundingClientRect?.();
  const cx = evt.clientX ?? (rect ? rect.left : 40);
  const cy = evt.clientY ?? (rect ? rect.bottom : 40);
  tip.style.left = `${Math.min(cx + pad, Math.max(8, maxX))}px`;
  tip.style.top = `${Math.min(cy + pad, Math.max(8, maxY))}px`;
}

export function hideTooltip() {
  const tip = document.getElementById("tufte-tooltip");
  if (!tip) return;
  tip.style.opacity = "0";
}

let mobileSheetDismissCb = null;
let mobileSheetWired = false;

function ensureMobileSheetElements() {
  if (typeof document === "undefined") return null;
  let backdrop = document.getElementById("mobile-sheet-backdrop");
  if (!backdrop) {
    backdrop = document.createElement("div");
    backdrop.className = "mobile-sheet-backdrop";
    backdrop.id = "mobile-sheet-backdrop";
    backdrop.hidden = true;
    backdrop.innerHTML = `
      <div class="mobile-sheet" id="mobile-sheet" role="dialog" aria-modal="true" aria-label="Detail view">
        <div class="mobile-sheet-header">
          <div class="mobile-sheet-drag-handle" aria-hidden="true"></div>
          <button type="button" class="mobile-sheet-close" id="mobile-sheet-close" aria-label="Close detail sheet">×</button>
        </div>
        <div class="mobile-sheet-body" id="mobile-sheet-body"></div>
      </div>
    `;
    document.body.appendChild(backdrop);
  }
  if (!mobileSheetWired) {
    mobileSheetWired = true;
    const closeBtn = backdrop.querySelector("#mobile-sheet-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => closeMobileSheet({ clearSelection: true }));
    }
    backdrop.addEventListener("click", (evt) => {
      if (evt.target === backdrop) {
        closeMobileSheet({ clearSelection: true });
      }
    });
    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && isMobileSheetOpen()) {
        evt.preventDefault();
        closeMobileSheet({ clearSelection: true });
      }
    });
  }
  return {
    backdrop,
    sheet: backdrop.querySelector("#mobile-sheet"),
    body: backdrop.querySelector("#mobile-sheet-body"),
  };
}

export function isMobileSheetOpen() {
  if (typeof document === "undefined") return false;
  const backdrop = document.getElementById("mobile-sheet-backdrop");
  return Boolean(backdrop && !backdrop.hidden);
}

/**
 * Open the shared mobile bottom sheet (used on <= 960px viewports) and render content
 * into its scrollable body. Dismissing invokes onDismiss to clear active selection state.
 */
export function openMobileSheet(renderIntoBody, { onDismiss = null } = {}) {
  const els = ensureMobileSheetElements();
  if (!els || !els.body) return;
  hideTooltip();
  mobileSheetDismissCb = typeof onDismiss === "function" ? onDismiss : null;
  els.body.innerHTML = "";
  if (typeof renderIntoBody === "function") {
    renderIntoBody(els.body);
  }
  els.backdrop.hidden = false;
  els.body.scrollTop = 0;
}

export function closeMobileSheet({ clearSelection = true } = {}) {
  if (typeof document === "undefined") return;
  const backdrop = document.getElementById("mobile-sheet-backdrop");
  const body = document.getElementById("mobile-sheet-body");
  if (backdrop) backdrop.hidden = true;
  if (body) body.innerHTML = "";
  const cb = mobileSheetDismissCb;
  mobileSheetDismissCb = null;
  if (clearSelection && cb) {
    cb();
  }
}

export function formatConditionSummary(row) {
  const lines = [`model: ${row.model}`];
  const cond = row.condition || {};
  for (const [k, v] of Object.entries(cond)) {
    if (k === "model" || v == null) continue;
    if (k === "harness" && typeof v === "object") {
      const hName = v.name || row._harness || row.harness;
      const hVer = v.version || row._harnessVersion || row.harness_version;
      if (hName) lines.push(`harness: ${hName}`);
      if (hVer) lines.push(`harness_version: ${hVer}`);
      if (v.config != null) lines.push(`harness_config: ${JSON.stringify(v.config)}`);
      continue;
    }
    lines.push(`${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`);
  }
  if (!cond.harness && (row._harness || row.harness)) {
    lines.push(`harness: ${row._harness || row.harness}`);
    if (row._harnessVersion || row.harness_version) {
      lines.push(`harness_version: ${row._harnessVersion || row.harness_version}`);
    }
  }
  return lines.join("\n");
}

export function getActivePromptGroup(snapshot = state.snapshot) {
  if (!snapshot) return null;
  const prompts = snapshot.meta?.prompts;
  if (Array.isArray(prompts) && prompts.length > 0) {
    return (
      prompts.find((p) => p.prompt_key === state.selectedPromptKey) ||
      prompts.find((p) => p.prompt_key === snapshot.meta?.default_prompt_key) ||
      prompts[0]
    );
  }
  return {
    prompt_key: null,
    study: null,
    label: null,
    user_prompt: snapshot.meta?.user_prompt ?? null,
    trial_count: snapshot.meta?.trial_count ?? 0,
    condition_count: snapshot.meta?.condition_count ?? 0,
  };
}

export function getActivePromptRows(snapshot = state.snapshot) {
  const rows = snapshot?.rows || [];
  if (!snapshot) return rows;
  const prompts = snapshot.meta?.prompts;
  if (state.selectedPromptKey && Array.isArray(prompts) && prompts.length > 0) {
    const hasPromptKeys = rows.some((r) => r.prompt_key != null);
    if (hasPromptKeys) {
      return rows.filter((r) => r.prompt_key === state.selectedPromptKey);
    }
  }
  return rows;
}

export function getActivePromptSnapshot(snapshot = state.snapshot) {
  if (!snapshot) return snapshot;
  const prompts = snapshot.meta?.prompts;
  if (!Array.isArray(prompts) || prompts.length === 0) {
    return snapshot;
  }
  const group = getActivePromptGroup(snapshot);
  const rows = getActivePromptRows(snapshot);
  return {
    ...snapshot,
    meta: {
      ...snapshot.meta,
      user_prompt: group ? group.user_prompt : snapshot.meta?.user_prompt ?? null,
      trial_count: group ? group.trial_count : rows.reduce((acc, r) => acc + (r.trial_count || 0), 0),
      condition_count: group ? group.condition_count : rows.length,
    },
    rows,
  };
}

function buildModelCatalogFromRows(rows) {
  const byLineage = new Map();
  const modelSet = new Set();

  for (const row of rows || []) {
    modelSet.add(row.model);
    if (!byLineage.has(row._lineage)) {
      byLineage.set(row._lineage, {
        lineage: row._lineage,
        modelsMap: new Map(),
        subLineagesSet: new Set(),
      });
    }
    const linEntry = byLineage.get(row._lineage);
    if (row._subLineage) linEntry.subLineagesSet.add(row._subLineage);
    if (!linEntry.modelsMap.has(row.model)) {
      linEntry.modelsMap.set(row.model, {
        model: row.model,
        shortModel: row._shortModel,
        lineage: row._lineage,
        subLineage: row._subLineage,
        openness: row._openness,
        conditionCount: 0,
        displayNames: new Set(),
      });
    }
    const mEntry = linEntry.modelsMap.get(row.model);
    mEntry.conditionCount += 1;
    if (row.display_name) mEntry.displayNames.add(row.display_name);
  }

  const allModels = Array.from(modelSet).sort((a, b) => a.localeCompare(b));
  const modelCatalog = Array.from(byLineage.values())
    .sort((a, b) => a.lineage.localeCompare(b.lineage))
    .map((lin) => {
      const models = Array.from(lin.modelsMap.values()).sort((a, b) =>
        a.shortModel.localeCompare(b.shortModel)
      );
      const hasSubLineages = lin.subLineagesSet.size >= 2;
      const subGroups = [];
      if (hasSubLineages) {
        const bySub = new Map();
        for (const m of models) {
          const key = m.subLineage || "";
          if (!bySub.has(key)) bySub.set(key, []);
          bySub.get(key).push(m);
        }
        const subKeys = Array.from(bySub.keys()).sort((a, b) => {
          if (!a) return 1;
          if (!b) return -1;
          return a.localeCompare(b);
        });
        for (const sk of subKeys) {
          subGroups.push({
            subLineage: sk || "Other",
            models: bySub.get(sk),
          });
        }
      }
      return {
        lineage: lin.lineage,
        hasSubLineages,
        subGroups,
        models,
      };
    });

  return { allModels, modelCatalog };
}

function syncPromptScope(snapshot = state.snapshot, { preserveModelSubset = true } = {}) {
  const prevAllCount = state.allModels.length;
  const hadExplicitSubset =
    preserveModelSubset && prevAllCount > 0 && state.selectedModels.size < prevAllCount;
  const prevSelected = new Set(state.selectedModels);

  const activeSnap = getActivePromptSnapshot(snapshot);
  const { allModels, modelCatalog } = buildModelCatalogFromRows(activeSnap?.rows || []);
  state.allModels = allModels;
  state.modelCatalog = modelCatalog;
  if (hadExplicitSubset) {
    state.selectedModels = new Set(allModels.filter((m) => prevSelected.has(m)));
  } else {
    state.selectedModels = new Set(allModels);
  }

  const { hasRaw, harnessNames } = getPresentHarnesses(activeSnap);
  state.hasRawRows = hasRaw;
  state.presentHarnesses = harnessNames;
  state.harnessSet = getDefaultHarnessSet(activeSnap);

  const harnessSnap = getHarnessFilteredSnapshot(activeSnap);
  state.snapshotSummary = computeSnapshotSummary(harnessSnap);
  state.presentReasoning = new Set(
    (activeSnap?.rows || []).map((r) => r._reasoning || deriveReasoningSetting(r))
  );
  state.reasoningSet = getDefaultReasoningSet(activeSnap);
  return activeSnap;
}

export function prepareSnapshot(snapshot) {
  state.snapshot = snapshot;
  for (const row of snapshot.rows || []) {
    const trials = [];
    for (const cell of Object.values(row.cells || {})) {
      for (const t of cell.trials || []) {
        trials.push(t);
      }
    }
    trials.sort((a, b) => a.slot_index - b.slot_index);
    row._allTrials = trials;
    row._baseDisplayName = row.display_name;
    row._harness = row.harness || (row.condition?.harness?.name ? String(row.condition.harness.name) : null);
    row._harnessVersion =
      row.harness_version || (row.condition?.harness?.version ? String(row.condition.harness.version) : null);
    row._harnessKey = row._harness || RAW_HARNESS_KEY;
    row._lab = row.model.includes("/") ? row.model.split("/")[0] : "other";
    row._labDisplay = formatProviderLab(row.model);
    row._shortModel = row.model.includes("/") ? row.model.split("/", 2)[1] : row.model;
    row._lineage = row.lineage || (row.model.includes("/") ? row.model.split("/")[0] : row.model);
    row._lineageDisplay = formatRowLineage(row);
    row._subLineage = row.sub_lineage || null;
    row._openness = row.openness || "unknown";
    row._reasoning = deriveReasoningSetting(row);
  }

  const prompts = snapshot.meta?.prompts;
  if (Array.isArray(prompts) && prompts.length > 0) {
    state.selectedPromptKey = snapshot.meta?.default_prompt_key || prompts[0].prompt_key;
  } else {
    state.selectedPromptKey = null;
  }

  syncPromptScope(snapshot, { preserveModelSubset: false });
  return snapshot;
}

export function setSelectedPromptKey(promptKey, onPromptChange) {
  if (!state.snapshot || promptKey === state.selectedPromptKey) return;
  state.selectedPromptKey = promptKey;
  state.selectedSidenote = null;
  state.lastChipIdx = null;

  const activeSnap = syncPromptScope(state.snapshot, { preserveModelSubset: true });
  if (typeof document !== "undefined") {
    closeMobileSheet({ clearSelection: false });
    updateModelTriggerSummary();
    renderModelPopover(onPromptChange);
    buildHarnessChips(activeSnap, onPromptChange);
    buildReasoningPresets(getHarnessFilteredSnapshot(activeSnap), onPromptChange);
    buildReasoningChips(activeSnap, onPromptChange);
    buildRangesPanel(activeSnap, onPromptChange);
    updateFiltersToggleBadge();
  }
  if (onPromptChange) onPromptChange();
}

export function renderTrialsListHtml(trials) {
  return trials
    .map((t) => {
      const priorTurns = Array.isArray(t.prior_turns) ? t.prior_turns : [];
      const priorHtml = priorTurns.length
        ? `
          <div class="sidenote-prior-turns">
            ${priorTurns
              .map(
                (pt, idx) => `
                  <div class="sidenote-prior-turn">
                    <div class="sidenote-prior-label">Turn ${idx + 1}: ${escapeHtml(pt.prompt || "")}</div>
                    <div class="raw-snippet sidenote-prior-response">${escapeHtml(pt.response_text ?? "")}</div>
                    ${
                      pt.reasoning_text
                        ? `
                      <details class="reasoning-details">
                        <summary>Turn ${idx + 1} reasoning</summary>
                        <pre class="reasoning-text">${escapeHtml(pt.reasoning_text)}</pre>
                      </details>
                    `
                        : ""
                    }
                  </div>
                `
              )
              .join("")}
          </div>
        `
        : "";
      const finalLabel = priorTurns.length
        ? `<div class="sidenote-final-label">Turn ${priorTurns.length + 1} response</div>`
        : "";
      return `
      <div class="sidenote-item">
        <div class="sidenote-slot-meta">
          <strong>Slot ${t.slot_index}</strong> · ${escapeHtml(t.resolved_provider || "—")} · ${escapeHtml(formatCost(t.cost_usd))}
        </div>
        <div class="sidenote-slot-meta">
          Prompt: ${formatTok(t.prompt_tokens)} · Compl: ${formatTok(t.completion_tokens)} · Reas: ${formatTok(t.reasoning_tokens)} · Total: ${formatTok(t.total_tokens)} tok
        </div>
        <div class="sidenote-slot-meta">
          ${t.word ? `word: ${escapeHtml(t.word)}` : `exception: ${escapeHtml(t.exception || "unknown")}`}
        </div>
        ${priorHtml}
        ${finalLabel}
        <div class="raw-snippet">${escapeHtml(t.response_text ?? "")}</div>
        ${
          t.reasoning_text
            ? `
          <details class="reasoning-details">
            <summary>Reasoning text</summary>
            <pre class="reasoning-text">${escapeHtml(t.reasoning_text)}</pre>
          </details>
        `
            : ""
        }
      </div>
    `;
    })
    .join("");
}

export function computeFilteredView() {
  const snapshot = state.snapshot;
  const numField = activeNumericField();

  const matchedRows = [];
  const wordCounts = new Map();
  const excCounts = new Map();
  let totalTrials = 0;
  let singleWordCount = 0;

  for (const row of getActivePromptRows(snapshot)) {
    if (!state.selectedModels.has(row.model)) continue;
    if (!state.reasoningSet.has(row._reasoning)) continue;
    if (!state.harnessSet.has(getRowHarnessKey(row))) continue;

    const trials = row._allTrials.filter((t) => {
      for (const def of RANGE_DEFS) {
        const r = state.ranges[def.field];
        if (!r) continue;
        const val = t[def.field];
        if (val == null || Number.isNaN(val) || val < r[0] || val > r[1]) {
          return false;
        }
      }
      return true;
    });
    if (trials.length === 0) continue;

    for (const t of trials) {
      totalTrials += 1;
      if (t.word) {
        singleWordCount += 1;
        wordCounts.set(t.word, (wordCounts.get(t.word) || 0) + 1);
      } else {
        const exc = t.exception || "unknown";
        excCounts.set(exc, (excCounts.get(exc) || 0) + 1);
      }
    }
    matchedRows.push({ row, trials });
  }

  const rankedWords = Array.from(wordCounts.entries()).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0])
  );
  const topWord = rankedWords.length > 0 ? rankedWords[0][0] : null;
  const promotedWords = rankedWords
    .filter(([, c]) => c >= MIN_WORD_COUNT)
    .slice(0, MAX_WORD_COLUMNS);
  const promotedSet = new Set(promotedWords.map(([w]) => w));
  const otherCount = rankedWords
    .filter(([w]) => !promotedSet.has(w))
    .reduce((acc, [, c]) => acc + c, 0);
  const rankedExcs = Array.from(excCounts.entries()).sort(
    (a, b) => b[1] - a[1] || a[0].localeCompare(b[0])
  );

  const colBuckets = new Map();
  const addColTrial = (key, t) => {
    if (!colBuckets.has(key)) colBuckets.set(key, []);
    colBuckets.get(key).push(t);
  };

  for (const { trials } of matchedRows) {
    for (const t of trials) {
      if (t.word) {
        addColTrial(promotedSet.has(t.word) ? `word:${t.word}` : "other", t);
      } else {
        addColTrial(`exc:${t.exception || "unknown"}`, t);
      }
    }
  }

  const columns = [];
  for (const [w, c] of promotedWords) {
    const key = `word:${w}`;
    columns.push({
      key,
      label: w,
      kind: "word",
      count: c,
      share: totalTrials > 0 ? c / totalTrials : 0,
      is_top_word: w === topWord,
      stats: numField ? computeStats((colBuckets.get(key) || []).map((t) => t[numField])) : null,
    });
  }
  if (otherCount > 0) {
    columns.push({
      key: "other",
      label: "other",
      kind: "other",
      count: otherCount,
      share: totalTrials > 0 ? otherCount / totalTrials : 0,
      is_top_word: false,
      stats: numField ? computeStats((colBuckets.get("other") || []).map((t) => t[numField])) : null,
    });
  }
  for (const [exc, c] of rankedExcs) {
    const key = `exc:${exc}`;
    columns.push({
      key,
      label: exc,
      kind: "exception",
      count: c,
      share: totalTrials > 0 ? c / totalTrials : 0,
      is_top_word: false,
      stats: numField ? computeStats((colBuckets.get(key) || []).map((t) => t[numField])) : null,
    });
  }

  const harnessVersionsByPair = new Map();
  for (const { row } of matchedRows) {
    if (!row._harness || !row._harnessVersion) continue;
    const pairKey = `${row.model}\0${row._harness}`;
    if (!harnessVersionsByPair.has(pairKey)) harnessVersionsByPair.set(pairKey, new Set());
    harnessVersionsByPair.get(pairKey).add(row._harnessVersion);
  }

  const rows = matchedRows.map(({ row, trials }) => {
    const oneWordCount = trials.filter((t) => Boolean(t.word)).length;
    const oneWordRate = oneWordCount / trials.length;
    const topWordCount = topWord ? trials.filter((t) => t.word === topWord).length : 0;
    const topWordShare = topWordCount / trials.length;

    const baseDisplayName = row._baseDisplayName || row.display_name;
    let displayName = baseDisplayName;
    if (row._harness) {
      const pairKey = `${row.model}\0${row._harness}`;
      const versions = harnessVersionsByPair.get(pairKey);
      const showVersion = Boolean(row._harnessVersion && versions && versions.size >= 2);
      const suffix = showVersion ? `${row._harness}@${row._harnessVersion}` : row._harness;
      displayName = `${baseDisplayName} · ${suffix}`;
    }

    const cells = {};
    for (const t of trials) {
      const colKey = t.word
        ? promotedSet.has(t.word)
          ? `word:${t.word}`
          : "other"
        : `exc:${t.exception || "unknown"}`;
      if (!cells[colKey]) cells[colKey] = { count: 0, share: 0, trials: [] };
      cells[colKey].trials.push(t);
    }
    for (const cell of Object.values(cells)) {
      cell.count = cell.trials.length;
      cell.share = cell.count / trials.length;
    }

    return {
      ...row,
      display_name: displayName,
      trial_count: trials.length,
      one_word_count: oneWordCount,
      one_word_rate: oneWordRate,
      top_word_share: topWordShare,
      token_stats: numField ? computeStats(trials.map((t) => t[numField])) : null,
      cells,
      _filteredTrials: trials,
    };
  });

  const dir = state.sortDir === "asc" ? 1 : -1;
  rows.sort((a, b) => {
    if (state.metric === "overall") {
      if (a.top_word_share !== b.top_word_share) {
        return (a.top_word_share - b.top_word_share) * dir;
      }
      if (a.one_word_rate !== b.one_word_rate) {
        return (a.one_word_rate - b.one_word_rate) * dir;
      }
      return a.display_name.localeCompare(b.display_name);
    }
    const sa = a.token_stats;
    const sb = b.token_stats;
    if (!sa && !sb) return a.display_name.localeCompare(b.display_name);
    if (!sa) return 1;
    if (!sb) return -1;
    if (sa.median !== sb.median) return (sa.median - sb.median) * dir;
    if (sa.mean !== sb.mean) return (sa.mean - sb.mean) * dir;
    return a.display_name.localeCompare(b.display_name);
  });

  return {
    columns,
    rows,
    totals: {
      trial_count: totalTrials,
      condition_count: rows.length,
      one_word_count: singleWordCount,
      one_word_rate: totalTrials > 0 ? singleWordCount / totalTrials : 0,
      top_word: topWord,
    },
  };
}

export function updateModelTriggerSummary() {
  const el = document.getElementById("filter-model-summary");
  if (!el) return;
  const total = state.allModels.length;
  const selected = state.selectedModels.size;
  if (selected === total) {
    el.textContent = `All (${total})`;
    return;
  }
  if (selected === 0) {
    el.textContent = `None (0/${total})`;
    return;
  }
  const fullLineages = [];
  let coveredCount = 0;
  for (const lin of state.modelCatalog) {
    const allInLin = lin.models.every((m) => state.selectedModels.has(m.model));
    if (allInLin) {
      fullLineages.push(lin.lineage);
      coveredCount += lin.models.length;
    }
  }
  if (coveredCount === selected && fullLineages.length >= 1 && fullLineages.length <= 2) {
    el.textContent = `${fullLineages.join(", ")} (${selected}/${total})`;
    return;
  }
  el.textContent = `${selected}/${total} models`;
}

export function setSelectedModels(nextSet, onFilterChange) {
  state.selectedModels = nextSet;
  updateModelTriggerSummary();
  renderModelPopover(onFilterChange);
  updateFiltersToggleBadge();
  if (onFilterChange) onFilterChange();
}

function setsEqual(a, b) {
  if (a.size !== b.size) return false;
  for (const v of a) {
    if (!b.has(v)) return false;
  }
  return true;
}

export function renderModelPopover(onFilterChange) {
  const presetsHost = document.getElementById("model-presets");
  const treeHost = document.getElementById("model-tree");
  if (!presetsHost || !treeHost) return;

  const allEntries = state.modelCatalog.flatMap((lin) => lin.models);
  const hasUnknown = allEntries.some((m) => m.openness === "unknown");

  const presetItems = [
    { label: "All", models: state.allModels },
    { label: "None", models: [] },
    ...OPENNESS_PRESETS
      .filter((p) => p.key !== "unknown" || hasUnknown)
      .map((p) => ({
        label: p.label,
        models: allEntries.filter((m) => m.openness === p.key).map((m) => m.model),
      })),
  ];

  presetsHost.innerHTML = "";
  for (const preset of presetItems) {
    const presetSet = new Set(preset.models);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    if (setsEqual(state.selectedModels, presetSet)) {
      btn.classList.add("is-active");
    }
    btn.textContent = preset.label;
    btn.addEventListener("click", () => {
      setSelectedModels(new Set(preset.models), onFilterChange);
    });
    presetsHost.appendChild(btn);
  }

  const q = state.modelSearch.trim().toLowerCase();
  const matchesQuery = (m) => {
    if (!q) return true;
    if (m.shortModel.toLowerCase().includes(q)) return true;
    if (m.model.toLowerCase().includes(q)) return true;
    if (m.lineage.toLowerCase().includes(q)) return true;
    if (m.subLineage && m.subLineage.toLowerCase().includes(q)) return true;
    for (const dn of m.displayNames) {
      if (dn.toLowerCase().includes(q)) return true;
    }
    return false;
  };

  treeHost.innerHTML = "";
  let anyRendered = false;

  const makeCheckboxRow = ({ labelText, labelClass, countText, groupModels, onOnly }) => {
    const rowEl = document.createElement("div");
    rowEl.className = "tree-row";

    const lbl = document.createElement("label");
    lbl.className = "tree-check-label";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    const selectedInGroup = groupModels.filter((id) => state.selectedModels.has(id)).length;
    const allChecked = groupModels.length > 0 && selectedInGroup === groupModels.length;
    const someChecked = selectedInGroup > 0 && selectedInGroup < groupModels.length;
    cb.checked = allChecked;
    cb.indeterminate = someChecked;

    cb.addEventListener("change", () => {
      const next = new Set(state.selectedModels);
      if (allChecked) {
        groupModels.forEach((id) => next.delete(id));
      } else {
        groupModels.forEach((id) => next.add(id));
      }
      setSelectedModels(next, onFilterChange);
    });

    const textSpan = document.createElement("span");
    textSpan.className = labelClass;
    textSpan.textContent = labelText;
    lbl.appendChild(cb);
    lbl.appendChild(textSpan);

    if (countText != null) {
      const cntSpan = document.createElement("span");
      cntSpan.className = "tree-count";
      cntSpan.textContent = countText;
      lbl.appendChild(cntSpan);
    }

    const onlyBtn = document.createElement("button");
    onlyBtn.type = "button";
    onlyBtn.className = "only-btn";
    onlyBtn.textContent = "only";
    onlyBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      onOnly();
    });

    rowEl.appendChild(lbl);
    rowEl.appendChild(onlyBtn);
    return rowEl;
  };

  const makeModelRow = (m) =>
    makeCheckboxRow({
      labelText: m.shortModel,
      labelClass: "tree-model-name",
      countText: `(${m.conditionCount})`,
      groupModels: [m.model],
      onOnly: () => setSelectedModels(new Set([m.model]), onFilterChange),
    });

  for (const lin of state.modelCatalog) {
    const matchingModels = lin.models.filter(matchesQuery);
    if (matchingModels.length === 0) continue;
    anyRendered = true;

    const linAllIds = lin.models.map((m) => m.model);
    const linWrap = document.createElement("div");
    linWrap.className = "tree-lineage";
    linWrap.appendChild(
      makeCheckboxRow({
        labelText: lin.lineage,
        labelClass: "tree-lineage-name",
        countText: null,
        groupModels: linAllIds,
        onOnly: () => setSelectedModels(new Set(linAllIds), onFilterChange),
      })
    );

    const childrenWrap = document.createElement("div");
    childrenWrap.className = "tree-children";

    if (lin.hasSubLineages) {
      for (const sg of lin.subGroups) {
        const matchingSub = sg.models.filter(matchesQuery);
        if (matchingSub.length === 0) continue;
        const subIds = sg.models.map((m) => m.model);
        const subWrap = document.createElement("div");
        subWrap.className = "tree-sublineage";
        subWrap.appendChild(
          makeCheckboxRow({
            labelText: sg.subLineage,
            labelClass: "tree-sublineage-name",
            countText: null,
            groupModels: subIds,
            onOnly: () => setSelectedModels(new Set(subIds), onFilterChange),
          })
        );
        const subChildren = document.createElement("div");
        subChildren.className = "tree-children";
        for (const m of matchingSub) {
          subChildren.appendChild(makeModelRow(m));
        }
        subWrap.appendChild(subChildren);
        childrenWrap.appendChild(subWrap);
      }
    } else {
      for (const m of matchingModels) {
        childrenWrap.appendChild(makeModelRow(m));
      }
    }

    linWrap.appendChild(childrenWrap);
    treeHost.appendChild(linWrap);
  }

  if (!anyRendered) {
    const empty = document.createElement("div");
    empty.className = "tree-empty";
    empty.textContent = "No matching models.";
    treeHost.appendChild(empty);
  }
}

export function positionModelPopover() {
  if (typeof document === "undefined" || typeof window === "undefined") return;
  const pop = document.getElementById("model-popover");
  if (!pop || pop.hidden) return;
  pop.style.left = "0px";
  pop.style.right = "auto";
  const pad = 12;
  const rect = pop.getBoundingClientRect();
  let shift = 0;
  if (rect.right > window.innerWidth - pad) {
    shift -= rect.right - (window.innerWidth - pad);
  }
  if (rect.left + shift < pad) {
    shift += pad - (rect.left + shift);
  }
  if (shift !== 0) {
    pop.style.left = `${Math.round(shift)}px`;
  }
}

export function setModelPopoverOpen(open, returnFocus = false, onFilterChange = null) {
  state.modelPopoverOpen = open;
  const btn = document.getElementById("filter-model-btn");
  const pop = document.getElementById("model-popover");
  if (!btn || !pop) return;
  btn.setAttribute("aria-expanded", String(open));
  pop.hidden = !open;
  if (open) {
    renderModelPopover(onFilterChange);
    positionModelPopover();
    const input = document.getElementById("model-search-input");
    if (input) input.focus();
  } else if (returnFocus) {
    btn.focus();
  }
}

export function isDefaultReasoningPresetActive() {
  if (!state.presentReasoning.has("default")) return false;
  const activePresent = Array.from(state.presentReasoning).filter((k) => state.reasoningSet.has(k));
  return activePresent.length === 1 && activePresent[0] === "default";
}

export function isAllReasoningPresetActive() {
  if (state.presentReasoning.size === 0) return false;
  for (const k of state.presentReasoning) {
    if (!state.reasoningSet.has(k)) return false;
  }
  return true;
}

export function updateReasoningPresetsUI() {
  if (typeof document === "undefined") return;
  const defActive = isDefaultReasoningPresetActive();
  const allActive = isAllReasoningPresetActive() && !defActive;
  document.querySelectorAll("#reasoning-presets .preset-pill").forEach((btn) => {
    const active = btn.dataset.preset === "default" ? defActive : allActive;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

export function countActiveSecondaryFilters() {
  let count = 0;
  if (state.allModels.length > 0 && state.selectedModels.size < state.allModels.length) {
    count += 1;
  }
  if (!isDefaultReasoningPresetActive() && !isAllReasoningPresetActive()) {
    count += 1;
  }
  for (const def of RANGE_DEFS) {
    if (state.ranges[def.field] != null) count += 1;
  }
  if (state.metric !== "overall") count += 1;
  if (state.sortDir !== "desc") count += 1;
  return count;
}

export function updateFiltersToggleBadge() {
  if (typeof document === "undefined") return;
  const btn = document.getElementById("filters-toggle-btn");
  const label = document.getElementById("filters-toggle-label");
  if (!btn || !label) return;
  const count = countActiveSecondaryFilters();
  label.textContent = count > 0 ? `Filters & metrics (${count})` : "Filters & metrics";
  btn.classList.toggle("has-active-filters", count > 0);
}

export function buildReasoningPresets(snapshot, onFilterChange) {
  if (typeof document === "undefined") return;
  const group = document.getElementById("reasoning-preset-group");
  const host = document.getElementById("reasoning-presets");
  if (!group || !host) return;

  const summary = state.snapshotSummary || computeSnapshotSummary(snapshot);
  const showPresets = summary.hasDefault && summary.presentReasoning.size > 1;
  group.hidden = !showPresets;
  host.innerHTML = "";
  if (!showPresets) return;

  const defaultScopeLabel =
    summary.defaultDistinctModels === summary.defaultConditions
      ? `${summary.defaultConditions} ${summary.defaultConditions === 1 ? "model" : "models"}`
      : `${summary.defaultConditions} conditions`;
  const pills = [
    {
      key: "default",
      label: `Default (${defaultScopeLabel} · ${summary.defaultTopWordPct}%)`,
      tooltip: `Default reasoning only: ${summary.defaultTopWordTrials}/${summary.defaultTrials} trials (${summary.defaultTopWordPctExact}%) produced "${summary.topWord || "top word"}" across ${defaultScopeLabel}.`,
      apply: () => {
        state.reasoningSet = new Set(["default"]);
      },
    },
    {
      key: "all",
      label: `All reasoning (${summary.totalConditions} · ${summary.topWordPct}%)`,
      tooltip: `All reasoning settings: ${summary.topWordTrials}/${summary.totalTrials} trials (${summary.topWordPctExact}%) produced "${summary.topWord || "top word"}" across ${summary.totalConditions} conditions.`,
      apply: () => {
        state.reasoningSet = new Set(summary.presentReasoning);
      },
    },
  ];

  for (const p of pills) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "seg-btn preset-pill";
    btn.dataset.preset = p.key;
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      p.apply();
      updateChipClasses();
      updateReasoningPresetsUI();
      updateFiltersToggleBadge();
      if (onFilterChange) onFilterChange();
    });
    btn.addEventListener("mouseenter", (evt) => showTooltip(evt, p.tooltip));
    btn.addEventListener("focus", (evt) => showTooltip(evt, p.tooltip));
    btn.addEventListener("mouseleave", hideTooltip);
    btn.addEventListener("blur", hideTooltip);
    host.appendChild(btn);
  }

  updateReasoningPresetsUI();
}

export function updateHarnessChipClasses() {
  if (typeof document === "undefined") return;
  document.querySelectorAll("#filter-harness .chip-btn").forEach((btn) => {
    const active = state.harnessSet.has(btn.dataset.key);
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

export function buildHarnessChips(snapshot, onFilterChange) {
  if (typeof document === "undefined") return;
  const group = document.getElementById("harness-filter-group");
  const host = document.getElementById("filter-harness");
  if (!group || !host) return;

  const { harnessNames, allKeys } = getPresentHarnesses(snapshot);
  const showStrip = harnessNames.length > 0;
  group.hidden = !showStrip;
  host.innerHTML = "";
  if (!showStrip) return;

  for (const key of allKeys) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    const active = state.harnessSet.has(key);
    if (active) btn.classList.add("is-active");
    btn.setAttribute("aria-pressed", String(active));
    btn.textContent = key === RAW_HARNESS_KEY ? "Raw" : key;
    btn.dataset.key = key;
    btn.addEventListener("click", () => {
      if (state.harnessSet.has(key)) {
        state.harnessSet.delete(key);
      } else {
        state.harnessSet.add(key);
      }
      updateHarnessChipClasses();
      const activeSnap = getActivePromptSnapshot(state.snapshot);
      const harnessSnap = getHarnessFilteredSnapshot(activeSnap);
      state.snapshotSummary = computeSnapshotSummary(harnessSnap);
      buildReasoningPresets(harnessSnap, onFilterChange);
      if (onFilterChange) onFilterChange();
    });
    host.appendChild(btn);
  }
}

export function updateChipClasses() {
  if (typeof document === "undefined") return;
  document.querySelectorAll("#filter-reasoning .chip-btn").forEach((btn) => {
    btn.classList.toggle("is-active", state.reasoningSet.has(btn.dataset.key));
  });
}

export function buildReasoningChips(snapshot, onFilterChange) {
  const present = new Set((snapshot.rows || []).map((r) => r._reasoning));
  const host = document.getElementById("filter-reasoning");
  host.innerHTML = "";

  REASONING_GROUPS.forEach((group, gIdx) => {
    if (gIdx > 0) {
      const sep = document.createElement("span");
      sep.className = "chip-sep";
      sep.textContent = "|";
      host.appendChild(sep);
    }
    group.forEach((key) => {
      const idx = REASONING_ORDER.indexOf(key);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      if (state.reasoningSet.has(key)) btn.classList.add("is-active");
      if (!present.has(key)) btn.classList.add("is-unavailable");
      btn.textContent = key;
      btn.dataset.key = key;
      btn.addEventListener("click", (evt) => {
        if (evt.shiftKey && state.lastChipIdx != null) {
          const lo = Math.min(state.lastChipIdx, idx);
          const hi = Math.max(state.lastChipIdx, idx);
          for (let i = lo; i <= hi; i += 1) {
            if (state.lastChipTarget) state.reasoningSet.add(REASONING_ORDER[i]);
            else state.reasoningSet.delete(REASONING_ORDER[i]);
          }
        } else {
          const nextActive = !state.reasoningSet.has(key);
          if (nextActive) state.reasoningSet.add(key);
          else state.reasoningSet.delete(key);
          state.lastChipIdx = idx;
          state.lastChipTarget = nextActive;
        }
        updateChipClasses();
        updateReasoningPresetsUI();
        updateFiltersToggleBadge();
        onFilterChange();
      });
      host.appendChild(btn);
    });
  });
}

function formatRangeValue(val, isCost) {
  return isCost ? formatCostPer1k(val) : formatTokCompact(val);
}

function formatRangeReadout(range, minVal, maxVal, isCost) {
  const [lo, hi] = range || [minVal, maxVal];
  const unit = isCost ? " / 1k" : " tok";
  return `${formatRangeValue(lo, isCost)} – ${formatRangeValue(hi, isCost)}${unit}`;
}

export function updateRangesSummaryBadges(onFilterChange) {
  const host = document.getElementById("ranges-active-badges");
  const toggleBtn = document.getElementById("ranges-toggle-btn");
  if (!host || !toggleBtn) return;

  const activeDefs = RANGE_DEFS.filter((d) => state.ranges[d.field] != null);
  const labelSpan = toggleBtn.querySelector("span:first-child");
  if (labelSpan) {
    labelSpan.textContent = activeDefs.length > 0 ? `Ranges (${activeDefs.length})` : "Ranges";
  }

  host.innerHTML = "";
  updateFiltersToggleBadge();
  if (state.rangesOpen) return;

  for (const def of activeDefs) {
    const [lo, hi] = state.ranges[def.field];
    const badge = document.createElement("span");
    badge.className = "range-badge";
    const text = document.createElement("span");
    text.textContent = `${def.shortLabel}: ${formatRangeValue(lo, def.isCost)}–${formatRangeValue(hi, def.isCost)}${def.isCost ? "/1k" : ""}`;
    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "range-badge-clear";
    clearBtn.setAttribute("aria-label", `Clear ${def.label} range`);
    clearBtn.textContent = "×";
    clearBtn.addEventListener("click", () => {
      state.ranges[def.field] = null;
      buildRangesPanel(getActivePromptSnapshot(state.snapshot), onFilterChange);
      if (onFilterChange) onFilterChange();
    });
    badge.appendChild(text);
    badge.appendChild(clearBtn);
    host.appendChild(badge);
  }
}

export function buildRangesPanel(snapshot, onFilterChange) {
  const grid = document.getElementById("ranges-grid");
  if (!grid) return;
  grid.innerHTML = "";

  const isTouchOrCompact = isTouchLikeDevice() || isMobileSheetViewport();
  const W = 180;
  const H = isTouchOrCompact ? 40 : 26;

  for (const def of RANGE_DEFS) {
    const card = document.createElement("div");
    card.className = "range-card";

    const hdr = document.createElement("div");
    hdr.className = "range-card-hdr";

    const title = document.createElement("span");
    title.className = "control-label";
    title.textContent = def.label;

    const actions = document.createElement("div");
    actions.className = "range-card-actions";

    const readout = document.createElement("span");
    readout.className = "brush-readout";

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "range-clear-btn";
    clearBtn.textContent = "×";
    clearBtn.title = `Clear ${def.label} range`;
    clearBtn.hidden = state.ranges[def.field] == null;

    actions.appendChild(readout);
    actions.appendChild(clearBtn);
    hdr.appendChild(title);
    hdr.appendChild(actions);
    card.appendChild(hdr);

    const host = document.createElement("div");
    host.className = "range-brush-host";
    card.appendChild(host);
    grid.appendChild(card);

    const values = [];
    for (const row of snapshot.rows || []) {
      for (const t of row._allTrials) {
        const v = t[def.field];
        if (v != null && !Number.isNaN(v)) values.push(v);
      }
    }

    if (values.length === 0) {
      readout.textContent = def.isCost ? "no cost data" : "no token data";
      continue;
    }

    const minVal = d3.min(values);
    const maxVal = d3.max(values);
    const spanMin = minVal;
    const spanMax = maxVal === minVal ? minVal + (def.isCost ? 0.0001 : 1) : maxVal;

    let x;
    if (def.scale === "symlog" || spanMin <= 0) {
      const constant = def.isCost ? Math.max(1e-6, spanMax / 1000) : 10;
      x = d3.scaleSymlog().constant(constant).domain([spanMin, spanMax]).range([0, W]);
    } else {
      x = d3.scaleLog().domain([spanMin, spanMax]).range([0, W]);
    }

    const pxValues = values.map((v) => x(v));
    const bins = d3.bin().domain([0, W]).thresholds(18)(pxValues);
    const yMax = d3.max(bins, (b) => b.length) || 1;
    const y = d3.scaleLinear().domain([0, yMax]).range([H - 2, 2]);

    const svg = d3
      .select(host)
      .append("svg")
      .attr("width", W)
      .attr("height", H)
      .attr("aria-label", `${def.label} range spark-histogram filter`);

    svg
      .append("line")
      .attr("x1", 0)
      .attr("x2", W)
      .attr("y1", H - 1)
      .attr("y2", H - 1)
      .attr("stroke", "var(--tufte-rule-subtle)");

    svg
      .selectAll("rect.hist-bar")
      .data(bins)
      .join("rect")
      .attr("class", "hist-bar")
      .attr("x", (d) => d.x0)
      .attr("width", (d) => Math.max(1, d.x1 - d.x0 - 0.5))
      .attr("y", (d) => (d.length > 0 ? y(d.length) : H - 1))
      .attr("height", (d) => (d.length > 0 ? H - 1 - y(d.length) : 0))
      .attr("fill", "var(--tufte-series-default)")
      .attr("opacity", 0.55);

    const syncCardUI = (range) => {
      readout.textContent = formatRangeReadout(range, minVal, maxVal, def.isCost);
      clearBtn.hidden = range == null;
      updateRangesSummaryBadges(onFilterChange);
    };
    syncCardUI(state.ranges[def.field]);

    const brush = d3
      .brushX()
      .handleSize(isTouchOrCompact ? 12 : 6)
      .extent([
        [0, 0],
        [W, H],
      ])
      .on("brush end", (evt) => {
        if (!evt.sourceEvent) return;
        if (!evt.selection) {
          state.ranges[def.field] = null;
          syncCardUI(null);
          if (onFilterChange) onFilterChange();
          return;
        }
        const [px0, px1] = evt.selection;
        if (px1 - px0 < 2) {
          state.ranges[def.field] = null;
          syncCardUI(null);
          if (onFilterChange) onFilterChange();
          return;
        }
        let lo = x.invert(px0);
        let hi = x.invert(px1);
        if (!def.isCost) {
          lo = Math.round(lo);
          hi = Math.round(hi);
        }
        lo = Math.max(minVal, lo);
        hi = Math.min(maxVal, hi);
        if (lo <= minVal && hi >= maxVal) {
          state.ranges[def.field] = null;
        } else {
          state.ranges[def.field] = [lo, hi];
        }
        syncCardUI(state.ranges[def.field]);
        if (onFilterChange) onFilterChange();
      });

    const brushG = svg.append("g").attr("class", "brush").call(brush);
    if (state.ranges[def.field]) {
      const [lo, hi] = state.ranges[def.field];
      brushG.call(brush.move, [x(lo), x(hi)]);
    }

    clearBtn.addEventListener("click", () => {
      state.ranges[def.field] = null;
      brushG.call(brush.move, null);
      syncCardUI(null);
      if (onFilterChange) onFilterChange();
    });
  }

  updateRangesSummaryBadges(onFilterChange);
  updateFiltersToggleBadge();
}

export function setAllTrialsView(onChange) {
  state.selectedModels = new Set(state.allModels);
  state.modelSearch = "";
  const searchInput = typeof document !== "undefined" ? document.getElementById("model-search-input") : null;
  if (searchInput) searchInput.value = "";
  state.reasoningSet = new Set(state.presentReasoning.size > 0 ? state.presentReasoning : REASONING_ORDER);
  state.lastChipIdx = null;
  for (const def of RANGE_DEFS) {
    state.ranges[def.field] = null;
  }
  state.metric = "overall";
  state.sortDir = "desc";

  if (typeof document !== "undefined") {
    document.querySelectorAll("#metric-toggle .seg-btn").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.metric === "overall");
    });
    const scaleBtn = document.getElementById("scale-toggle-btn");
    if (scaleBtn) scaleBtn.hidden = true;
    const sortBtn = document.getElementById("sort-dir-btn");
    if (sortBtn) sortBtn.textContent = "↓";
  }

  updateModelTriggerSummary();
  renderModelPopover(onChange);
  updateChipClasses();
  updateReasoningPresetsUI();
  buildRangesPanel(getActivePromptSnapshot(state.snapshot), onChange);
  updateFiltersToggleBadge();
  if (onChange) onChange();
}

export function resetFilters(onReset) {
  const activeSnap = getActivePromptSnapshot(state.snapshot);
  state.selectedModels = new Set(state.allModels);
  state.modelSearch = "";
  const searchInput = typeof document !== "undefined" ? document.getElementById("model-search-input") : null;
  if (searchInput) searchInput.value = "";
  state.reasoningSet = getDefaultReasoningSet(activeSnap);
  state.harnessSet = getDefaultHarnessSet(activeSnap);
  const harnessSnap = getHarnessFilteredSnapshot(activeSnap);
  state.snapshotSummary = computeSnapshotSummary(harnessSnap);
  state.lastChipIdx = null;
  for (const def of RANGE_DEFS) {
    state.ranges[def.field] = null;
  }
  updateModelTriggerSummary();
  renderModelPopover(onReset);
  updateHarnessChipClasses();
  updateChipClasses();
  buildReasoningPresets(harnessSnap, onReset);
  buildRangesPanel(activeSnap, onReset);
  updateFiltersToggleBadge();
  if (onReset) onReset();
}
