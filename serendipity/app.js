/* global d3 */

const CELL_W = 72;
const CELL_H = 24;
const HEADER_H = 112;
const BAR_MAX_H = 54;
const BAR_BASE_Y = -30;
const MARGIN_LEFT = 252;
const RIGHT_OVERALL_W = 96;
const RIGHT_TOKEN_W = 216;
const WHISKER_W = 52;
const ROW_DIVIDER_EVERY = 5;
const MIN_WORD_COUNT = 2;
const MAX_WORD_COLUMNS = 15;

const REASONING_GROUPS = [
  ["default"],
  ["none", "minimal", "low", "medium", "high", "xhigh", "max"],
  ["enabled"],
];
const REASONING_ORDER = REASONING_GROUPS.flat();

const state = {
  snapshot: null,
  modelFilter: "",
  reasoningSet: new Set(REASONING_ORDER),
  lastChipIdx: null,
  lastChipTarget: true,
  tokenRange: null, // [lo, hi] or null
  metric: "overall", // "overall" | "reasoning_tokens" | "total_tokens"
  logScale: true,
  sortDir: "desc", // "desc" | "asc"
  selectedSidenote: null,
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function truncateLabel(label, maxChars = 11) {
  if (!label || label.length <= maxChars) return label || "";
  return `${label.slice(0, maxChars - 1)}…`;
}

function formatCost(costUsd) {
  if (costUsd == null || Number.isNaN(costUsd)) return "—";
  return `$${Number(costUsd).toFixed(5)}`;
}

function formatTok(val) {
  if (val == null || Number.isNaN(val)) return "—";
  return Math.round(val).toLocaleString("en-US");
}

function formatTokCompact(val) {
  if (val == null || Number.isNaN(val)) return "—";
  if (val >= 10000) return `${(val / 1000).toFixed(1)}k`;
  return Math.round(val).toLocaleString("en-US");
}

function activeTokenField() {
  return state.metric === "total_tokens" ? "total_tokens" : "reasoning_tokens";
}

function deriveReasoningSetting(row) {
  const r = row.condition && row.condition.reasoning;
  if (!r) return "default";
  if (r.effort) return String(r.effort);
  if (r.enabled === true) return "enabled";
  if (r.enabled === false) return "none";
  return "default";
}

function computeStats(values) {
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

function formatStatsTooltip(title, stats) {
  if (!stats) return `${title}\nn=0 (no token data)`;
  return [
    `${title} (n=${stats.n})`,
    `min: ${formatTok(stats.min)} · Q1: ${formatTok(stats.q1)}`,
    `med: ${formatTok(stats.median)} · mean: ${formatTok(stats.mean)}`,
    `Q3: ${formatTok(stats.q3)} · max: ${formatTok(stats.max)}`,
  ].join("\n");
}

function isDarkMode() {
  return Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
}

function makeColorScales(dark) {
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

function relativeLuminance(rgbColor) {
  const c = d3.rgb(rgbColor);
  const toLinear = (v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * toLinear(c.r) + 0.7152 * toLinear(c.g) + 0.0722 * toLinear(c.b);
}

function contrastInk(fillColor) {
  return relativeLuminance(fillColor) > 0.36
    ? "var(--tufte-ink-on-light)"
    : "var(--tufte-ink-on-dark)";
}

function showTooltip(evt, text) {
  const tip = document.getElementById("tufte-tooltip");
  tip.textContent = text;
  tip.style.opacity = "1";
  const pad = 12;
  const maxX = window.innerWidth - 330;
  const maxY = window.innerHeight - 110;
  const cx = evt.clientX ?? (evt.target?.getBoundingClientRect?.().left || 40);
  const cy = evt.clientY ?? (evt.target?.getBoundingClientRect?.().top || 40);
  tip.style.left = `${Math.min(cx + pad, Math.max(8, maxX))}px`;
  tip.style.top = `${Math.min(cy + pad, Math.max(8, maxY))}px`;
}

function hideTooltip() {
  const tip = document.getElementById("tufte-tooltip");
  tip.style.opacity = "0";
}

function formatConditionSummary(row) {
  const lines = [`model: ${row.model}`];
  const cond = row.condition || {};
  for (const [k, v] of Object.entries(cond)) {
    if (k === "model" || v == null) continue;
    lines.push(`${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`);
  }
  return lines.join("\n");
}

function prepareSnapshot(snapshot) {
  for (const row of snapshot.rows || []) {
    const trials = [];
    for (const cell of Object.values(row.cells || {})) {
      for (const t of cell.trials || []) {
        trials.push(t);
      }
    }
    trials.sort((a, b) => a.slot_index - b.slot_index);
    row._allTrials = trials;
    row._lab = row.model.includes("/") ? row.model.split("/")[0] : "other";
    row._shortModel = row.model.includes("/") ? row.model.split("/", 2)[1] : row.model;
    row._reasoning = deriveReasoningSetting(row);
  }
  return snapshot;
}

function syncRoute() {
  const isAbout = window.location.hash === "#about";
  document.getElementById("view-explore").hidden = isAbout;
  document.getElementById("view-about").hidden = !isAbout;
  document.getElementById("nav-explore").classList.toggle("is-active", !isAbout);
  document.getElementById("nav-about").classList.toggle("is-active", isAbout);
}

function renderAboutProvenance(snapshot) {
  const { meta } = snapshot;
  const exportedDate = meta.exported_at ? meta.exported_at.slice(0, 19).replace("T", " ") + " UTC" : "—";
  const oneWordPct = meta.trial_count > 0
    ? Math.round((meta.single_word_count / meta.trial_count) * 100)
    : 0;
  const items = [
    ["Exported", exportedDate],
    ["Batches", (meta.batch_names || []).join(", ") || (meta.batch_ids || []).join(", ") || "—"],
    ["Batch IDs", (meta.batch_ids || []).join(", ") || "—"],
    ["Tags", (meta.tags || []).join(", ") || meta.tag || "—"],
    ["Stages", (meta.stages || []).join(", ") || (meta.stage != null ? String(meta.stage) : "—")],
    ["Prompt", meta.user_prompt || "—"],
    ["Normalization", meta.normalization_version || "v1"],
    ["Trials / Conditions", `${meta.trial_count} / ${meta.condition_count}`],
    ["1-Word Compliance", `${meta.single_word_count}/${meta.trial_count} (${oneWordPct}%)`],
    ["Exceptions", String(meta.exception_count)],
    ["Unique Words", String(meta.unique_word_count)],
    ["Top Word", meta.top_word || "—"],
  ];
  document.getElementById("about-provenance").innerHTML = items
    .map(([k, v]) => `
      <div class="prov-item">
        <span class="prov-label">${escapeHtml(k)}</span>
        <span class="prov-value">${escapeHtml(v)}</span>
      </div>
    `)
    .join("");
}

function buildModelSelect(snapshot) {
  const select = document.getElementById("filter-model");
  const byLab = new Map();
  for (const row of snapshot.rows || []) {
    if (!byLab.has(row._lab)) byLab.set(row._lab, new Map());
    const modelsMap = byLab.get(row._lab);
    modelsMap.set(row.model, (modelsMap.get(row.model) || 0) + 1);
  }

  const labs = Array.from(byLab.keys()).sort();
  let html = `<option value="">All labs &amp; models (${snapshot.rows.length})</option>`;
  for (const lab of labs) {
    const modelsMap = byLab.get(lab);
    const labCondCount = Array.from(modelsMap.values()).reduce((a, b) => a + b, 0);
    html += `<optgroup label="${escapeHtml(lab)}">`;
    html += `<option value="lab:${escapeHtml(lab)}">All ${escapeHtml(lab)} (${labCondCount})</option>`;
    for (const model of Array.from(modelsMap.keys()).sort()) {
      const shortName = model.includes("/") ? model.split("/", 2)[1] : model;
      const cnt = modelsMap.get(model);
      html += `<option value="model:${escapeHtml(model)}">${escapeHtml(shortName)}${cnt > 1 ? ` (${cnt})` : ""}</option>`;
    }
    html += `</optgroup>`;
  }
  select.innerHTML = html;
  select.value = state.modelFilter;
}

function buildReasoningChips(snapshot) {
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
        renderAll();
      });
      host.appendChild(btn);
    });
  });
}

function updateChipClasses() {
  document.querySelectorAll("#filter-reasoning .chip-btn").forEach((btn) => {
    btn.classList.toggle("is-active", state.reasoningSet.has(btn.dataset.key));
  });
}

function buildTokenBrush(snapshot) {
  const field = activeTokenField();
  document.getElementById("token-brush-label").textContent =
    field === "total_tokens" ? "Total tokens" : "Reasoning tokens";

  const host = document.getElementById("token-brush-host");
  const readout = document.getElementById("token-brush-readout");
  host.innerHTML = "";

  const values = [];
  for (const row of snapshot.rows || []) {
    for (const t of row._allTrials) {
      if (t[field] != null && !Number.isNaN(t[field])) {
        values.push(t[field]);
      }
    }
  }

  if (values.length === 0) {
    readout.textContent = "no token data";
    return;
  }

  const minVal = d3.min(values);
  const maxVal = d3.max(values);
  const spanMin = minVal;
  const spanMax = maxVal === minVal ? minVal + 1 : maxVal;

  const W = 136;
  const H = 24;
  const x = d3.scaleLinear().domain([spanMin, spanMax]).range([0, W]);
  const bins = d3.bin().domain([spanMin, spanMax]).thresholds(18)(values);
  const yMax = d3.max(bins, (b) => b.length) || 1;
  const y = d3.scaleLinear().domain([0, yMax]).range([H - 2, 2]);

  const svg = d3.select(host)
    .append("svg")
    .attr("width", W)
    .attr("height", H)
    .attr("aria-label", "Token range spark-histogram filter");

  svg.append("line")
    .attr("x1", 0)
    .attr("x2", W)
    .attr("y1", H - 1)
    .attr("y2", H - 1)
    .attr("stroke", "var(--tufte-rule-subtle)");

  svg.selectAll("rect.hist-bar")
    .data(bins)
    .join("rect")
    .attr("class", "hist-bar")
    .attr("x", (d) => x(d.x0))
    .attr("width", (d) => Math.max(1, x(d.x1) - x(d.x0) - 0.5))
    .attr("y", (d) => (d.length > 0 ? y(d.length) : H - 1))
    .attr("height", (d) => (d.length > 0 ? H - 1 - y(d.length) : 0))
    .attr("fill", "var(--tufte-series-default)")
    .attr("opacity", 0.55);

  const updateReadout = (range) => {
    if (!range) {
      readout.textContent = `${formatTokCompact(minVal)} – ${formatTokCompact(maxVal)} tok`;
    } else {
      readout.textContent = `${formatTokCompact(range[0])} – ${formatTokCompact(range[1])} tok`;
    }
  };
  updateReadout(state.tokenRange);

  const brush = d3.brushX()
    .extent([[0, 0], [W, H]])
    .on("brush end", (evt) => {
      if (!evt.sourceEvent) return;
      if (!evt.selection) {
        state.tokenRange = null;
        updateReadout(null);
        renderAll();
        return;
      }
      const [px0, px1] = evt.selection;
      if (px1 - px0 < 2) {
        state.tokenRange = null;
        updateReadout(null);
        renderAll();
        return;
      }
      const lo = Math.round(x.invert(px0));
      const hi = Math.round(x.invert(px1));
      if (lo <= minVal && hi >= maxVal) {
        state.tokenRange = null;
      } else {
        state.tokenRange = [lo, hi];
      }
      updateReadout(state.tokenRange);
      renderAll();
    });

  const brushG = svg.append("g").attr("class", "brush").call(brush);
  if (state.tokenRange) {
    brushG.call(brush.move, [x(state.tokenRange[0]), x(state.tokenRange[1])]);
  }
}

function computeFilteredView() {
  const snapshot = state.snapshot;
  const tokField = activeTokenField();
  const range = state.tokenRange;

  const matchedRows = [];
  const wordCounts = new Map();
  const excCounts = new Map();
  let totalTrials = 0;
  let singleWordCount = 0;

  for (const row of snapshot.rows || []) {
    if (state.modelFilter.startsWith("lab:")) {
      if (row._lab !== state.modelFilter.slice(4)) continue;
    } else if (state.modelFilter.startsWith("model:")) {
      if (row.model !== state.modelFilter.slice(6)) continue;
    }
    if (!state.reasoningSet.has(row._reasoning)) continue;

    const trials = range
      ? row._allTrials.filter((t) => t[tokField] != null && t[tokField] >= range[0] && t[tokField] <= range[1])
      : row._allTrials;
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

  const rankedWords = Array.from(wordCounts.entries())
    .sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]));
  const topWord = rankedWords.length > 0 ? rankedWords[0][0] : null;
  const promotedWords = rankedWords
    .filter(([, c]) => c >= MIN_WORD_COUNT)
    .slice(0, MAX_WORD_COLUMNS);
  const promotedSet = new Set(promotedWords.map(([w]) => w));
  const otherCount = rankedWords
    .filter(([w]) => !promotedSet.has(w))
    .reduce((acc, [, c]) => acc + c, 0);
  const rankedExcs = Array.from(excCounts.entries())
    .sort((a, b) => (b[1] - a[1]) || a[0].localeCompare(b[0]));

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
      stats: computeStats((colBuckets.get(key) || []).map((t) => t[tokField])),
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
      stats: computeStats((colBuckets.get("other") || []).map((t) => t[tokField])),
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
      stats: computeStats((colBuckets.get(key) || []).map((t) => t[tokField])),
    });
  }

  const rows = matchedRows.map(({ row, trials }) => {
    const oneWordCount = trials.filter((t) => Boolean(t.word)).length;
    const oneWordRate = oneWordCount / trials.length;
    const topWordCount = topWord ? trials.filter((t) => t.word === topWord).length : 0;
    const topWordShare = topWordCount / trials.length;

    const cells = {};
    for (const t of trials) {
      const colKey = t.word
        ? (promotedSet.has(t.word) ? `word:${t.word}` : "other")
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
      trial_count: trials.length,
      one_word_count: oneWordCount,
      one_word_rate: oneWordRate,
      top_word_share: topWordShare,
      token_stats: computeStats(trials.map((t) => t[tokField])),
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

function showCellSidenote(row, col, cell) {
  state.selectedSidenote = { type: "cell", conditionId: row.condition_id, colKey: col.key };
  const panel = document.getElementById("cell-sidenote");
  if (!panel) return;
  const sharePct = Math.round(cell.share * 100);
  const condJson = JSON.stringify(row.condition || {}, null, 2);

  panel.innerHTML = `
    <h3>${escapeHtml(row.display_name)} → ${escapeHtml(col.label)}</h3>
    <p class="sidenote-meta">${cell.count} of ${row.trial_count} slots (${sharePct}%)</p>
    <details class="condition-details">
      <summary>Condition spec (<code>${escapeHtml(row.model)}</code>)</summary>
      <pre class="condition-spec">${escapeHtml(condJson)}</pre>
    </details>
    <div style="margin-top:0.75rem;">
      ${cell.trials.map((t) => `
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
          <div class="raw-snippet">${escapeHtml(t.response_text ?? "")}</div>
          ${t.reasoning_text ? `
            <details class="reasoning-details">
              <summary>Reasoning text</summary>
              <pre class="reasoning-text">${escapeHtml(t.reasoning_text)}</pre>
            </details>
          ` : ""}
        </div>
      `).join("")}
    </div>
  `;
}

function showConditionSidenote(row) {
  state.selectedSidenote = { type: "row", conditionId: row.condition_id };
  const panel = document.getElementById("cell-sidenote");
  if (!panel) return;
  const pct = Math.round(row.one_word_rate * 100);
  const condJson = JSON.stringify(row.condition || {}, null, 2);
  panel.innerHTML = `
    <h3>${escapeHtml(row.display_name)}</h3>
    <p class="sidenote-meta">${escapeHtml(row.model)} · 1-Word: ${row.one_word_count}/${row.trial_count} (${pct}%)</p>
    <pre class="condition-spec">${escapeHtml(condJson)}</pre>
  `;
}

function renderMatrix(view) {
  const root = document.getElementById("matrix-root");
  const prevScrollLeft = root.querySelector(".matrix-words-header-scroll")?.scrollLeft || 0;
  root.innerHTML = "";

  const { columns, rows, totals } = view;
  const promptText = state.snapshot.meta.user_prompt || "Give me one word.";

  const chatBand = document.createElement("div");
  chatBand.className = "chat-prompt-band";
  chatBand.innerHTML = `
    <div class="chat-prompt-box">
      <div class="chat-user-row">
        <span class="chat-bubble">“${escapeHtml(promptText)}”</span>
      </div>
      <div class="chat-assistant-line">
        <strong>Assistant</strong> (${totals.trial_count} ${totals.trial_count === 1 ? "trial" : "trials"} · ${totals.condition_count} ${totals.condition_count === 1 ? "condition" : "conditions"}):
      </div>
    </div>
  `;
  root.appendChild(chatBand);

  if (totals.trial_count === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <p>No matching Trials for the current filter selection.</p>
      <button type="button" class="reset-btn" id="empty-reset-btn">Reset filters</button>
    `;
    root.appendChild(empty);
    document.getElementById("empty-reset-btn").addEventListener("click", resetFilters);
    return;
  }

  const splitLayout = document.createElement("div");
  splitLayout.className = "split-layout";
  splitLayout.innerHTML = `
    <div class="matrix-outer-wrap">
      <div class="matrix-sticky-header" id="matrix-sticky-header"></div>
      <div id="matrix-body-host"></div>
    </div>
    <aside class="sidenote-panel" id="cell-sidenote">
      <h3>Cell detail</h3>
      <p>Click any occupied cell to inspect verbatim slot responses, reasoning traces, provider, token breakdown, and cost. Click a row label to inspect the Condition spec.</p>
    </aside>
  `;
  root.appendChild(splitLayout);

  const isTokenMetric = state.metric !== "overall";
  const rightMarginW = isTokenMetric ? RIGHT_TOKEN_W : RIGHT_OVERALL_W;
  const leftCols = columns.filter((c) => c.kind !== "exception");
  const excCols = columns.filter((c) => c.kind === "exception");
  const wordsFullW = leftCols.length * CELL_W;
  const excW = excCols.length * CELL_W;
  const rightW = excW + rightMarginW;
  const gridH = rows.length * CELL_H;
  const bodyH = gridH + 28;
  const scales = makeColorScales(isDarkMode());

  const maxColCount = d3.max(columns, (c) => c.count) || 1;
  const colStatsList = columns.map((c) => c.stats).filter(Boolean);
  const colYMin = colStatsList.length ? d3.min(colStatsList, (s) => s.min) : 0;
  const colYMaxRaw = colStatsList.length ? d3.max(colStatsList, (s) => s.max) : 1;
  const colYLogMin = Math.max(1, colYMin);
  const colYLogMax = Math.max(colYLogMin * 2, colYMaxRaw);
  const colYLinMax = colYMaxRaw === colYMin ? colYMin + 1 : colYMaxRaw;
  const colYScale = state.logScale
    ? d3.scaleLog().domain([colYLogMin, colYLogMax]).range([BAR_BASE_Y, BAR_BASE_Y - BAR_MAX_H])
    : d3.scaleLinear().domain([colYMin, colYLinMax]).range([BAR_BASE_Y, BAR_BASE_Y - BAR_MAX_H]);
  const colYPos = (v) => colYScale(state.logScale ? Math.max(colYLogMin, v) : v);

  const rowStatsList = rows.map((r) => r.token_stats).filter(Boolean);
  const rowXMin = rowStatsList.length ? d3.min(rowStatsList, (s) => s.min) : 0;
  const rowXMaxRaw = rowStatsList.length ? d3.max(rowStatsList, (s) => s.max) : 1;
  const rowXLogMin = Math.max(1, rowXMin);
  const rowXLogMax = Math.max(rowXLogMin * 2, rowXMaxRaw);
  const rowXLinMax = rowXMaxRaw === rowXMin ? rowXMin + 1 : rowXMaxRaw;
  const rowWhiskerScale = state.logScale
    ? d3.scaleLog().domain([rowXLogMin, rowXLogMax]).range([0, WHISKER_W])
    : d3.scaleLinear().domain([rowXMin, rowXLinMax]).range([0, WHISKER_W]);
  const rowXPos = (v) => rowWhiskerScale(state.logScale ? Math.max(rowXLogMin, v) : v);

  // --- Sticky Header Band ---
  const hdrWrap = d3.select("#matrix-sticky-header").append("div").attr("class", "matrix-split");
  const hdrLeftSvg = hdrWrap.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", MARGIN_LEFT)
    .attr("height", HEADER_H)
    .attr("viewBox", `0 0 ${MARGIN_LEFT} ${HEADER_H}`);
  const hdrLeftG = hdrLeftSvg.append("g").attr("transform", `translate(${MARGIN_LEFT},${HEADER_H})`);

  const hdrWordsScroll = hdrWrap.append("div").attr("class", "matrix-words-scroll matrix-words-header-scroll");
  const hdrWordsSvg = hdrWordsScroll.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", wordsFullW)
    .attr("height", HEADER_H)
    .attr("viewBox", `0 0 ${wordsFullW} ${HEADER_H}`);
  const hdrWordsG = hdrWordsSvg.append("g").attr("transform", `translate(0,${HEADER_H})`);

  const hdrRightSvg = hdrWrap.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", rightW)
    .attr("height", HEADER_H)
    .attr("viewBox", `0 0 ${rightW} ${HEADER_H}`);
  const hdrRightG = hdrRightSvg.append("g").attr("transform", `translate(0,${HEADER_H})`);

  // --- Body Band ---
  const bodyWrap = d3.select("#matrix-body-host").append("div").attr("class", "matrix-split");
  const bodyLeftSvg = bodyWrap.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", MARGIN_LEFT)
    .attr("height", bodyH)
    .attr("viewBox", `0 0 ${MARGIN_LEFT} ${bodyH}`);
  const bodyLeftG = bodyLeftSvg.append("g");

  const bodyWordsScroll = bodyWrap.append("div").attr("class", "matrix-words-scroll matrix-words-body-scroll");
  const bodyWordsSvg = bodyWordsScroll.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", wordsFullW)
    .attr("height", bodyH)
    .attr("viewBox", `0 0 ${wordsFullW} ${bodyH}`);
  const bodyWordsG = bodyWordsSvg.append("g");

  const bodyRightSvg = bodyWrap.append("svg")
    .attr("class", "tufte-svg")
    .attr("width", rightW)
    .attr("height", bodyH)
    .attr("viewBox", `0 0 ${rightW} ${bodyH}`);
  const bodyRightG = bodyRightSvg.append("g");

  // Sync horizontal scroll between sticky header and body
  const hdrScrollNode = hdrWordsScroll.node();
  const bodyScrollNode = bodyWordsScroll.node();
  let syncing = false;
  hdrScrollNode.addEventListener("scroll", () => {
    if (syncing) return;
    syncing = true;
    bodyScrollNode.scrollLeft = hdrScrollNode.scrollLeft;
    syncing = false;
  });
  bodyScrollNode.addEventListener("scroll", () => {
    if (syncing) return;
    syncing = true;
    hdrScrollNode.scrollLeft = bodyScrollNode.scrollLeft;
    syncing = false;
  });
  if (prevScrollLeft > 0) {
    hdrScrollNode.scrollLeft = prevScrollLeft;
    bodyScrollNode.scrollLeft = prevScrollLeft;
  }

  // Leader arrow from Assistant (...): down to the x-axis word labels
  hdrLeftG.append("path")
    .attr("d", `M -52 ${-HEADER_H} L -52 -25 Q -52 -15 -42 -15 L -6 -15`)
    .attr("fill", "none")
    .attr("stroke", "var(--tufte-text-secondary)")
    .attr("stroke-width", 1.2);
  hdrLeftG.append("polygon")
    .attr("points", "-8,-18 -2,-15 -8,-12")
    .attr("fill", "var(--tufte-text-secondary)");

  // Range-frame y-axis on left header when in token view
  if (isTokenMetric && colStatsList.length > 0) {
    const axisX = -10;
    const domMin = state.logScale ? colYLogMin : colYMin;
    const domMax = state.logScale ? colYLogMax : colYLinMax;
    const yTop = colYScale(domMax);
    const yBot = colYScale(domMin);
    hdrLeftG.append("line")
      .attr("x1", axisX)
      .attr("x2", axisX)
      .attr("y1", yTop)
      .attr("y2", yBot)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.9);

    const candidates = state.logScale
      ? [1, 10, 100, 1000, 10000, 100000].filter((v) => v > domMin && v < domMax)
      : d3.ticks(domMin, domMax, 2).filter((v) => v > domMin && v < domMax);

    const tickEntries = [{ val: domMin, label: formatTokCompact(colYMin), y: yBot }];
    for (const tv of candidates) {
      const ty = colYScale(tv);
      const lastY = tickEntries[tickEntries.length - 1].y;
      if (Math.abs(ty - yTop) >= 12 && Math.abs(ty - lastY) >= 12) {
        tickEntries.push({ val: tv, label: formatTokCompact(tv), y: ty });
      }
    }
    tickEntries.push({ val: domMax, label: formatTokCompact(colYMaxRaw), y: yTop });

    tickEntries.forEach(({ label, y: ty }) => {
      hdrLeftG.append("line")
        .attr("x1", axisX - 4)
        .attr("x2", axisX)
        .attr("y1", ty)
        .attr("y2", ty)
        .attr("stroke", "var(--tufte-rule)")
        .attr("stroke-width", 0.8);
      hdrLeftG.append("text")
        .attr("x", axisX - 7)
        .attr("y", ty)
        .attr("dy", "0.32em")
        .attr("text-anchor", "end")
        .attr("class", "direct-label muted")
        .style("font-family", "var(--tufte-sans)")
        .style("font-size", "10px")
        .text(label);
    });
  }

  // Dashed divider between words and exceptions
  if (leftCols.length > 0 && excCols.length > 0) {
    hdrRightG.append("line")
      .attr("x1", 0.5)
      .attr("x2", 0.5)
      .attr("y1", BAR_BASE_Y - BAR_MAX_H - 12)
      .attr("y2", -4)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.8)
      .attr("stroke-dasharray", "3 3");
    bodyRightG.append("line")
      .attr("x1", 0.5)
      .attr("x2", 0.5)
      .attr("y1", 0)
      .attr("y2", gridH + 22)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.8)
      .attr("stroke-dasharray", "3 3");
  }

  // Right margin column headers
  if (isTokenMetric) {
    hdrRightG.append("text")
      .attr("x", excW + 12)
      .attr("y", -12)
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.05em")
      .text("Median (min–max)");
    hdrRightG.append("text")
      .attr("x", excW + 128)
      .attr("y", -12)
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.05em")
      .text("1-Word");
  } else {
    hdrRightG.append("text")
      .attr("x", excW + 14)
      .attr("y", -12)
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.05em")
      .text("1-Word");
  }

  const totalPct = totals.trial_count > 0 ? Math.round(totals.one_word_rate * 100) : 0;
  bodyRightG.append("text")
    .attr("x", isTokenMetric ? excW + 128 : excW + 14)
    .attr("y", gridH + 18)
    .attr("class", "direct-label muted")
    .style("font-family", "var(--tufte-sans)")
    .style("font-size", "11px")
    .text(`${totals.one_word_count}/${totals.trial_count} (${totalPct}%)`);

  function roleColor(col) {
    if (col.is_top_word) return "var(--tufte-accent)";
    return col.kind === "exception" ? "var(--tufte-exception)" : "var(--tufte-series-default)";
  }

  function cellFill(col, share) {
    const t = Math.max(0, Math.min(1, share));
    if (col.is_top_word) return scales.topScale(t);
    if (col.kind === "exception") return scales.excScale(t);
    return scales.wordScale(t);
  }

  function drawHeaderGroup(targetG, colsList) {
    const listW = colsList.length * CELL_W;
    if (listW > 0 && !isTokenMetric) {
      targetG.append("line")
        .attr("x1", 0)
        .attr("x2", listW)
        .attr("y1", BAR_BASE_Y)
        .attr("y2", BAR_BASE_Y)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
    }

    const barW = Math.min(28, CELL_W - 26);
    const items = targetG.selectAll("g.col-metric")
      .data(colsList)
      .join("g")
      .attr("class", "col-metric");

    if (!isTokenMetric) {
      items.append("rect")
        .attr("x", (_, i) => i * CELL_W + (CELL_W - barW) / 2)
        .attr("y", (d) => BAR_BASE_Y - (d.count / maxColCount) * BAR_MAX_H)
        .attr("width", barW)
        .attr("height", (d) => Math.max(d.count > 0 ? 2 : 0, (d.count / maxColCount) * BAR_MAX_H))
        .attr("fill", (d) => roleColor(d));

      items.append("text")
        .attr("x", (_, i) => i * CELL_W + CELL_W / 2)
        .attr("y", (d) => BAR_BASE_Y - (d.count / maxColCount) * BAR_MAX_H - 4)
        .attr("text-anchor", "middle")
        .attr("class", "direct-label muted")
        .style("font-family", "var(--tufte-sans)")
        .style("font-size", "10.5px")
        .text((d) => (d.count > 0 ? `${d.count} (${Math.round(d.share * 100)}%)` : ""));
    } else {
      items.each(function (d, i) {
        const g = d3.select(this);
        const cx = i * CELL_W + CELL_W / 2;
        if (!d.stats) {
          g.append("text")
            .attr("x", cx)
            .attr("y", BAR_BASE_Y - BAR_MAX_H / 2)
            .attr("text-anchor", "middle")
            .attr("class", "direct-label muted")
            .style("font-size", "12px")
            .text("—");
          return;
        }
        const s = d.stats;
        const color = roleColor(d);
        g.attr("tabindex", 0)
          .style("cursor", "default")
          .on("mousemove", (evt) => showTooltip(evt, formatStatsTooltip(d.label, s)))
          .on("focus", (evt) => showTooltip(evt, formatStatsTooltip(d.label, s)))
          .on("mouseleave", hideTooltip)
          .on("blur", hideTooltip);

        // 1px min-max whisker
        g.append("line")
          .attr("x1", cx)
          .attr("x2", cx)
          .attr("y1", colYPos(s.max))
          .attr("y2", colYPos(s.min))
          .attr("stroke", color)
          .attr("stroke-opacity", 0.55)
          .attr("stroke-width", 1);

        // 3.5px Q1-Q3 IQR bar
        g.append("line")
          .attr("x1", cx)
          .attr("x2", cx)
          .attr("y1", colYPos(s.q3))
          .attr("y2", colYPos(s.q1))
          .attr("stroke", color)
          .attr("stroke-width", 3.5);

        // Role-colored median dot
        const medY = colYPos(s.median);
        g.append("circle")
          .attr("cx", cx)
          .attr("cy", medY)
          .attr("r", 3.4)
          .attr("fill", color)
          .attr("stroke", "var(--tufte-bg)")
          .attr("stroke-width", 0.8);

        // Direct median label
        g.append("text")
          .attr("x", cx + 6)
          .attr("y", medY)
          .attr("dy", "0.32em")
          .attr("class", "direct-label muted")
          .style("font-family", "var(--tufte-sans)")
          .style("font-size", "10px")
          .text(formatTokCompact(s.median));
      });
    }

    targetG.selectAll("text.col-hdr")
      .data(colsList)
      .join("text")
      .attr("x", (_, i) => i * CELL_W + CELL_W / 2)
      .attr("y", -12)
      .attr("text-anchor", "middle")
      .attr("class", (d) => (d.kind === "word" ? "direct-label" : "direct-label muted"))
      .style("font-size", "12px")
      .style("font-style", (d) => (d.is_top_word || d.kind === "other" ? "italic" : "normal"))
      .text((d) => truncateLabel(d.label, 11));
  }

  function drawBodyGroup(targetG, colsList) {
    targetG.selectAll("text.col-total")
      .data(colsList)
      .join("text")
      .attr("x", (_, i) => i * CELL_W + CELL_W / 2)
      .attr("y", gridH + 18)
      .attr("text-anchor", "middle")
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "11px")
      .text((d) => `${d.count}/${totals.trial_count}`);

    rows.forEach((row, rIdx) => {
      const ry = rIdx * CELL_H;
      colsList.forEach((col, cIdx) => {
        const cell = row.cells ? row.cells[col.key] : null;
        const count = cell ? cell.count : 0;
        const cx = cIdx * CELL_W;

        const fill = cell ? cellFill(col, cell.share) : "transparent";
        const ink = cell ? contrastInk(fill) : "var(--tufte-rule)";

        const cellG = targetG.append("g")
          .attr("transform", `translate(${cx},${ry})`)
          .style("cursor", cell ? "pointer" : "default");

        cellG.append("rect")
          .attr("x", 3)
          .attr("y", 2)
          .attr("width", CELL_W - 6)
          .attr("height", CELL_H - 4)
          .attr("fill", fill);

        cellG.append("text")
          .attr("x", CELL_W / 2)
          .attr("y", CELL_H / 2)
          .attr("dy", "0.35em")
          .attr("text-anchor", "middle")
          .style("font-family", "var(--tufte-sans)")
          .style("font-size", cell ? "11.5px" : "12.5px")
          .style("font-weight", cell && cell.share >= 0.4 ? "600" : "400")
          .style("fill", ink)
          .text(cell ? String(count) : "·");

        if (cell) {
          cellG
            .on("mousemove", (evt) => {
              const pct = Math.round(cell.share * 100);
              showTooltip(evt, `${row.display_name}\n${col.label}: ${count}/${row.trial_count} (${pct}%)`);
            })
            .on("mouseleave", hideTooltip)
            .on("click", () => showCellSidenote(row, col, cell));
        }
      });
    });
  }

  drawHeaderGroup(hdrWordsG, leftCols);
  drawHeaderGroup(hdrRightG, excCols);
  drawBodyGroup(bodyWordsG, leftCols);
  drawBodyGroup(bodyRightG, excCols);

  rows.forEach((row, rIdx) => {
    const ry = rIdx * CELL_H;

    if (rIdx > 0 && rIdx % ROW_DIVIDER_EVERY === 0) {
      bodyLeftG.append("line")
        .attr("x1", 8)
        .attr("x2", MARGIN_LEFT)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
      bodyWordsG.append("line")
        .attr("x1", 0)
        .attr("x2", wordsFullW)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
      bodyRightG.append("line")
        .attr("x1", 0)
        .attr("x2", rightW - 12)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
    }

    const rowLabel = bodyLeftG.append("text")
      .attr("x", MARGIN_LEFT - 10)
      .attr("y", ry + CELL_H / 2)
      .attr("dy", "0.35em")
      .attr("text-anchor", "end")
      .attr("class", "direct-label")
      .style("font-family", "var(--tufte-mono)")
      .style("font-size", "11px")
      .style("cursor", "pointer")
      .text(truncateLabel(row.display_name, 34));

    rowLabel
      .on("mousemove", (evt) => {
        showTooltip(evt, `${row.display_name}\n${formatConditionSummary(row)}`);
      })
      .on("mouseleave", hideTooltip)
      .on("click", () => showConditionSidenote(row));

    if (isTokenMetric) {
      const rs = row.token_stats;
      if (rs) {
        bodyRightG.append("text")
          .attr("x", excW + 52)
          .attr("y", ry + CELL_H / 2)
          .attr("dy", "0.35em")
          .attr("text-anchor", "end")
          .attr("class", "direct-label muted")
          .style("font-family", "var(--tufte-mono)")
          .style("font-size", "10.5px")
          .text(formatTokCompact(rs.median));

        const wg = bodyRightG.append("g")
          .attr("transform", `translate(${excW + 60},${ry + CELL_H / 2})`)
          .style("cursor", "default")
          .on("mousemove", (evt) => showTooltip(evt, formatStatsTooltip(row.display_name, rs)))
          .on("mouseleave", hideTooltip);

        wg.append("rect")
          .attr("x", -2)
          .attr("y", -CELL_H / 2)
          .attr("width", WHISKER_W + 4)
          .attr("height", CELL_H)
          .attr("fill", "transparent");
        wg.append("line")
          .attr("x1", rowXPos(rs.min))
          .attr("x2", rowXPos(rs.max))
          .attr("y1", 0)
          .attr("y2", 0)
          .attr("stroke", "var(--tufte-rule)")
          .attr("stroke-width", 1);
        wg.append("circle")
          .attr("cx", rowXPos(rs.median))
          .attr("cy", 0)
          .attr("r", 2.6)
          .attr("fill", "var(--tufte-series-default)");
      } else {
        bodyRightG.append("text")
          .attr("x", excW + 52)
          .attr("y", ry + CELL_H / 2)
          .attr("dy", "0.35em")
          .attr("text-anchor", "end")
          .attr("class", "direct-label muted")
          .style("font-size", "11px")
          .text("—");
      }
    }

    const ratePct = Math.round(row.one_word_rate * 100);
    bodyRightG.append("text")
      .attr("x", isTokenMetric ? excW + 128 : excW + 14)
      .attr("y", ry + CELL_H / 2)
      .attr("dy", "0.35em")
      .attr("class", row.one_word_rate < 1 ? "direct-label" : "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "11px")
      .style("fill", row.one_word_rate < 1 ? "var(--tufte-exception)" : null)
      .text(`${row.one_word_count}/${row.trial_count} (${ratePct}%)`);
  });

  // Restore sidenote selection if still present in filtered view
  if (state.selectedSidenote) {
    const sel = state.selectedSidenote;
    const matchedRow = rows.find((r) => r.condition_id === sel.conditionId);
    if (matchedRow) {
      if (sel.type === "row") {
        showConditionSidenote(matchedRow);
      } else if (sel.type === "cell") {
        const matchedCol = columns.find((c) => c.key === sel.colKey);
        const matchedCell = matchedRow.cells[sel.colKey];
        if (matchedCol && matchedCell) showCellSidenote(matchedRow, matchedCol, matchedCell);
      }
    }
  }
}

function renderCompanionTable(view) {
  const wrap = document.getElementById("companion-table-wrap");
  const summary = document.getElementById("companion-summary");
  const flatRows = [];
  for (const row of view.rows) {
    row._filteredTrials.forEach((trial, idx) => {
      flatRows.push({ row, trial, isFirstInRow: idx === 0 });
    });
  }
  summary.textContent = `Normalized trial data (${flatRows.length} matching trials)`;

  wrap.innerHTML = `
    <table class="tufte-table">
      <thead>
        <tr>
          <th>Condition</th>
          <th class="num">Slot</th>
          <th>Provider</th>
          <th>Word</th>
          <th>Exception</th>
          <th class="num">1-Word</th>
          <th class="num">Prompt tok</th>
          <th class="num">Compl tok</th>
          <th class="num">Reas tok</th>
          <th class="num">Total tok</th>
          <th class="num">Cost</th>
          <th>Raw response</th>
        </tr>
      </thead>
      <tbody>
        ${flatRows.map(({ row, trial, isFirstInRow }, idx) => `
          <tr class="${idx > 0 && isFirstInRow ? "separator" : ""}">
            <td class="model-name" title="${escapeHtml(row.model)}">${escapeHtml(row.display_name)}</td>
            <td class="num">${trial.slot_index}</td>
            <td>${escapeHtml(trial.resolved_provider || "—")}</td>
            <td>${escapeHtml(trial.word || "—")}</td>
            <td>${escapeHtml(trial.exception || "—")}</td>
            <td class="num">${trial.word ? "yes" : "no"}</td>
            <td class="num">${formatTok(trial.prompt_tokens)}</td>
            <td class="num">${formatTok(trial.completion_tokens)}</td>
            <td class="num">${formatTok(trial.reasoning_tokens)}</td>
            <td class="num">${formatTok(trial.total_tokens)}</td>
            <td class="num">${escapeHtml(formatCost(trial.cost_usd))}</td>
            <td><code>${escapeHtml(trial.response_text ?? "")}</code></td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

function renderAll() {
  const view = computeFilteredView();
  const meta = state.snapshot.meta;
  document.getElementById("match-counter").textContent =
    `Showing ${view.totals.trial_count}/${meta.trial_count} trials · ${view.totals.condition_count}/${meta.condition_count} conditions`;

  renderMatrix(view);
  renderCompanionTable(view);
}

function resetFilters() {
  state.modelFilter = "";
  state.reasoningSet = new Set(REASONING_ORDER);
  state.lastChipIdx = null;
  state.tokenRange = null;
  document.getElementById("filter-model").value = "";
  updateChipClasses();
  buildTokenBrush(state.snapshot);
  renderAll();
}

function wireControls() {
  document.getElementById("filter-model").addEventListener("change", (evt) => {
    state.modelFilter = evt.target.value;
    renderAll();
  });

  const scaleBtn = document.getElementById("scale-toggle-btn");
  const syncScaleBtn = () => {
    const isTok = state.metric !== "overall";
    scaleBtn.hidden = !isTok;
    scaleBtn.classList.toggle("is-active", state.logScale);
    scaleBtn.setAttribute("aria-pressed", String(state.logScale));
    scaleBtn.textContent = state.logScale ? "Log" : "Linear";
  };
  syncScaleBtn();

  scaleBtn.addEventListener("click", () => {
    state.logScale = !state.logScale;
    syncScaleBtn();
    renderAll();
  });

  document.querySelectorAll("#metric-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextMetric = btn.dataset.metric;
      if (nextMetric === state.metric) return;
      const prevField = activeTokenField();
      state.metric = nextMetric;
      const nextField = activeTokenField();
      document.querySelectorAll("#metric-toggle .seg-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.metric === nextMetric);
      });
      syncScaleBtn();
      if (prevField !== nextField) {
        state.tokenRange = null;
        buildTokenBrush(state.snapshot);
      }
      renderAll();
    });
  });

  const sortBtn = document.getElementById("sort-dir-btn");
  sortBtn.addEventListener("click", () => {
    state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
    sortBtn.textContent = state.sortDir === "desc" ? "↓" : "↑";
    renderAll();
  });

  document.getElementById("reset-filters-btn").addEventListener("click", resetFilters);
  window.addEventListener("hashchange", syncRoute);
}

async function init() {
  syncRoute();
  const res = await fetch("./snapshot.json");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} loading ./snapshot.json`);
  }
  const snapshot = await res.json();
  if (snapshot.schema_version !== "1") {
    throw new Error(`Unsupported snapshot schema_version: ${snapshot.schema_version}`);
  }

  state.snapshot = prepareSnapshot(snapshot);
  renderAboutProvenance(state.snapshot);
  buildModelSelect(state.snapshot);
  buildReasoningChips(state.snapshot);
  buildTokenBrush(state.snapshot);
  wireControls();
  renderAll();

  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      renderAll();
    });
  }
}

init().catch((err) => {
  const root = document.getElementById("matrix-root");
  if (root) {
    root.innerHTML = `<div class="empty-state"><p>Failed to load snapshot: ${escapeHtml(String(err))}</p></div>`;
  }
});
