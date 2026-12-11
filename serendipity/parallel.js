/* global d3 */

const DEFAULT_AXIS_ORDER = [
  "lab",
  "reasoning",
  "reasoning_tokens",
  "total_tokens",
  "cost_usd",
  "word_pct",
  "one_word_pct",
];

const MIN_VISIBLE_AXES = 2;

const pState = {
  axisOrder: [...DEFAULT_AXIS_ORDER],
  hiddenAxes: new Set(),
  invertedAxes: new Set(),
  brushes: new Map(), // axisId -> { type: "range", range: [lo, hi] } | { type: "set", values: Set<string> }
  colorBy: "lab", // "lab" | "reasoning" | "word_pct"
  targetWord: "serendipity",
  logScale: true,
  selectedConditionId: null,
};

function medianOrNull(trials, field) {
  const vals = [];
  for (const t of trials) {
    const v = t[field];
    if (v != null && !Number.isNaN(v)) vals.push(Number(v));
  }
  if (vals.length === 0) return null;
  return d3.median(vals);
}

function formatCostMed(val) {
  if (val == null || Number.isNaN(val)) return "—";
  if (val === 0) return "$0";
  if (val < 0.0001) return `$${val.toFixed(6)}`;
  return `$${val.toFixed(5)}`;
}

function formatPct(val) {
  if (val == null || Number.isNaN(val)) return "—";
  return `${Math.round(val)}%`;
}

function getAvailableWords(view, snapshot) {
  const promoted = (view.columns || [])
    .filter((c) => c.kind === "word")
    .map((c) => c.label);
  const all = new Set(promoted);
  if (snapshot?.meta?.top_word) all.add(snapshot.meta.top_word);
  // Ensure "serendipity" is listed if it appears in any filtered or unfiltered trial
  for (const row of snapshot?.rows || []) {
    for (const t of row._allTrials || []) {
      if (t.word === "serendipity") {
        all.add("serendipity");
        break;
      }
    }
    if (all.has("serendipity")) break;
  }
  if (all.size === 0) all.add("serendipity");
  return Array.from(all);
}

function buildConditionRecords(view, targetWord) {
  return (view.rows || []).map((row) => {
    const trials = row._filteredTrials || [];
    const wordCount = trials.filter((t) => t.word === targetWord).length;
    const wordPct = trials.length > 0 ? (wordCount / trials.length) * 100 : 0;
    return {
      condition_id: row.condition_id,
      row,
      display_name: row.display_name,
      lab: row._lab,
      reasoning: row._reasoning,
      reasoning_tokens: medianOrNull(trials, "reasoning_tokens"),
      total_tokens: medianOrNull(trials, "total_tokens"),
      cost_usd: medianOrNull(trials, "cost_usd"),
      word_pct: wordPct,
      one_word_pct: (row.one_word_rate || 0) * 100,
    };
  });
}

function buildAxisSpecs(records, ctx, plotH) {
  const labs = Array.from(new Set(records.map((r) => r.lab))).sort();
  const presentReasoning = new Set(records.map((r) => r.reasoning));
  const reasoningDomain = (ctx.reasoningOrder || []).filter((k) => presentReasoning.has(k));
  const reasoningVals = reasoningDomain.length > 0 ? reasoningDomain : ["default"];

  const makeNumericScale = (values, { allowSymlogZero = false, minFloor = 1, fixedDomain = null } = {}) => {
    if (fixedDomain) {
      return d3.scaleLinear().domain(fixedDomain);
    }
    const nums = values.filter((v) => v != null && Number.isFinite(v));
    if (nums.length === 0) {
      return d3.scaleLinear().domain([0, 1]);
    }
    const minVal = d3.min(nums);
    const maxVal = d3.max(nums);
    if (pState.logScale) {
      if (allowSymlogZero || minVal <= 0) {
        const constant = allowSymlogZero ? 10 : Math.max(1e-5, (maxVal || 1) * 0.01);
        const hi = Math.max(constant, maxVal);
        return d3.scaleSymlog().constant(constant).domain([Math.min(0, minVal), hi]);
      }
      const lo = Math.max(minFloor, minVal);
      const hi = Math.max(lo * 1.5, maxVal);
      return d3.scaleLog().domain([lo, hi]);
    }
    const hi = maxVal === minVal ? minVal + 1 : maxVal;
    return d3.scaleLinear().domain([minVal, hi]).nice();
  };

  const specs = {
    lab: {
      id: "lab",
      label: "Lab",
      shortLabel: "Lab",
      type: "point",
      domain: labs,
      format: (v) => v || "—",
    },
    reasoning: {
      id: "reasoning",
      label: "Reasoning",
      shortLabel: "Reasoning",
      type: "point",
      domain: reasoningVals,
      format: (v) => v || "—",
    },
    reasoning_tokens: {
      id: "reasoning_tokens",
      label: "Reas tok",
      shortLabel: "Reas tok",
      type: "numeric",
      isLoggable: true,
      scale: makeNumericScale(records.map((r) => r.reasoning_tokens), { allowSymlogZero: true }),
      format: (v) => ctx.formatTokCompact(v),
    },
    total_tokens: {
      id: "total_tokens",
      label: "Total tok",
      shortLabel: "Total tok",
      type: "numeric",
      isLoggable: true,
      scale: makeNumericScale(
        records.map((r) => (r.total_tokens != null && r.total_tokens > 0 ? r.total_tokens : null)),
        { allowSymlogZero: false, minFloor: 1 },
      ),
      format: (v) => ctx.formatTokCompact(v),
    },
    cost_usd: {
      id: "cost_usd",
      label: "Cost (USD)",
      shortLabel: "Cost",
      type: "numeric",
      isLoggable: true,
      scale: makeNumericScale(records.map((r) => r.cost_usd), { allowSymlogZero: false, minFloor: 1e-6 }),
      format: (v) => formatCostMed(v),
    },
    word_pct: {
      id: "word_pct",
      label: `% ${pState.targetWord}`,
      shortLabel: `% ${pState.targetWord}`,
      type: "numeric",
      isLoggable: false,
      scale: makeNumericScale([], { fixedDomain: [0, 100] }),
      format: (v) => formatPct(v),
    },
    one_word_pct: {
      id: "one_word_pct",
      label: "% 1-word",
      shortLabel: "% 1-word",
      type: "numeric",
      isLoggable: false,
      scale: makeNumericScale([], { fixedDomain: [0, 100] }),
      format: (v) => formatPct(v),
    },
  };

  for (const spec of Object.values(specs)) {
    const inverted = pState.invertedAxes.has(spec.id);
    if (spec.type === "point") {
      spec.scale = d3.scalePoint()
        .domain(spec.domain)
        .range(inverted ? [plotH, 0] : [0, plotH])
        .padding(0.25);
    } else {
      spec.scale.range(inverted ? [0, plotH] : [plotH, 0]);
    }
  }
  return specs;
}

function getAxisValue(record, axisId) {
  const val = record[axisId];
  if (val == null || (typeof val === "number" && !Number.isFinite(val))) return null;
  if (axisId === "total_tokens" && pState.logScale && val <= 0) return null;
  return val;
}

function isRecordBrushed(record, visibleAxes) {
  for (const axis of visibleAxes) {
    const brush = pState.brushes.get(axis.id);
    if (!brush) continue;
    const val = getAxisValue(record, axis.id);
    if (val == null) return false;
    if (brush.type === "set") {
      if (!brush.values.has(val)) return false;
    } else if (brush.type === "range") {
      const [lo, hi] = brush.range;
      if (val < lo - 1e-9 || val > hi + 1e-9) return false;
    }
  }
  return true;
}

function makeColorAccessor(records, ctx) {
  const dark = ctx.isDark;
  if (pState.colorBy === "word_pct") {
    const interp = dark
      ? d3.interpolateRgb("#52524c", "#fc8d62")
      : d3.interpolateRgb("#bdbdb3", "#b2182b");
    const scale = (v) => interp(Math.max(0, Math.min(1, (v || 0) / 100)));
    return {
      getColor: (r) => scale(r.word_pct),
      legendItems: [
        { label: `0% ${pState.targetWord}`, color: interp(0) },
        { label: `50%`, color: interp(0.5) },
        { label: `100%`, color: interp(1) },
      ],
    };
  }

  if (pState.colorBy === "reasoning") {
    const present = new Set(records.map((r) => r.reasoning));
    const keys = (ctx.reasoningOrder || []).filter((k) => present.has(k));
    const ramp = dark
      ? d3.interpolateRgb("#7c8798", "#fc8d62")
      : d3.interpolateRgb("#6c7888", "#b2182b");
    const colorMap = new Map();
    keys.forEach((k, idx) => {
      const t = keys.length <= 1 ? 0.5 : idx / (keys.length - 1);
      colorMap.set(k, ramp(t));
    });
    return {
      getColor: (r) => colorMap.get(r.reasoning) || (dark ? "#999999" : "#666666"),
      legendItems: keys.map((k) => ({ label: k, color: colorMap.get(k) })),
    };
  }

  // Default: Lab (muted Tufte categorical palette)
  const palette = dark
    ? ["#7aa6d6", "#e59866", "#67b7dc", "#b589d6", "#76c7be", "#d49b57", "#a0a098"]
    : ["#4e79a7", "#b35806", "#2b8cbe", "#7b3294", "#3d8c83", "#a6611a", "#666666"];
  const labs = Array.from(new Set(records.map((r) => r.lab))).sort();
  const colorMap = new Map();
  labs.forEach((lab, i) => colorMap.set(lab, palette[i % palette.length]));
  return {
    getColor: (r) => colorMap.get(r.lab) || palette[palette.length - 1],
    legendItems: labs.map((lab) => ({ label: lab, color: colorMap.get(lab) })),
  };
}

function formatRecordTooltip(record, visibleAxes) {
  const lines = [record.display_name];
  for (const axis of visibleAxes) {
    const val = getAxisValue(record, axis.id);
    lines.push(`${axis.label}: ${axis.format(val)}`);
  }
  return lines.join("\n");
}

function renderSummaryTable(tableHost, brushedRecords, targetWord, ctx, onSelectRecord) {
  const esc = ctx.escapeHtml;
  const sorted = [...brushedRecords].sort((a, b) => {
    if (b.word_pct !== a.word_pct) return b.word_pct - a.word_pct;
    return a.display_name.localeCompare(b.display_name);
  });

  tableHost.innerHTML = `
    <div class="pc-table-header">
      <span class="pc-table-title">Brushed Conditions (${sorted.length})</span>
      <span class="pc-table-hint">Click a row to inspect in sidenote</span>
    </div>
    <div class="table-wrap">
      <table class="tufte-table pc-summary-table">
        <thead>
          <tr>
            <th>Condition</th>
            <th>Lab</th>
            <th>Reasoning</th>
            <th class="num">Reas tok (med)</th>
            <th class="num">Total tok (med)</th>
            <th class="num">Cost (med)</th>
            <th class="num">% ${esc(targetWord)}</th>
            <th class="num">% 1-word</th>
          </tr>
        </thead>
        <tbody>
          ${sorted.map((r) => `
            <tr class="pc-summary-row${pState.selectedConditionId === r.condition_id ? " is-selected" : ""}" data-cid="${esc(r.condition_id)}">
              <td class="model-name" title="${esc(r.row.model)}">${esc(r.display_name)}</td>
              <td>${esc(r.lab)}</td>
              <td><code>${esc(r.reasoning)}</code></td>
              <td class="num">${esc(ctx.formatTokCompact(r.reasoning_tokens))}</td>
              <td class="num">${esc(ctx.formatTokCompact(r.total_tokens))}</td>
              <td class="num">${esc(formatCostMed(r.cost_usd))}</td>
              <td class="num">${esc(formatPct(r.word_pct))}</td>
              <td class="num">${esc(formatPct(r.one_word_pct))}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;

  tableHost.querySelectorAll("tr.pc-summary-row").forEach((tr) => {
    tr.addEventListener("click", () => {
      const cid = tr.dataset.cid;
      const rec = sorted.find((r) => r.condition_id === cid);
      if (rec) onSelectRecord(rec);
    });
  });
}

export function renderParallelView(root, ctx) {
  if (!root) return;
  const esc = ctx.escapeHtml;
  const { view, snapshot } = ctx;

  if (!view || view.totals.trial_count === 0) {
    root.innerHTML = `
      <div class="empty-state">
        <p>No matching Trials for the current filter selection.</p>
        <button type="button" class="reset-btn" id="parallel-empty-reset-btn">Reset filters</button>
      </div>
    `;
    const btn = root.querySelector("#parallel-empty-reset-btn");
    if (btn) btn.addEventListener("click", ctx.resetFilters);
    return;
  }

  const availableWords = getAvailableWords(view, snapshot);
  if (!availableWords.includes(pState.targetWord)) {
    pState.targetWord = availableWords[0] || "serendipity";
  }

  const records = buildConditionRecords(view, pState.targetWord);

  root.innerHTML = `
    <div class="pc-controls-bar" aria-label="Parallel coordinates controls">
      <div class="pc-control-group">
        <label class="control-label" for="pc-color-by">Color by</label>
        <select id="pc-color-by" class="tufte-select">
          <option value="lab">Lab</option>
          <option value="reasoning">Reasoning effort</option>
          <option value="word_pct">% ${esc(pState.targetWord)}</option>
        </select>
      </div>

      <div class="pc-control-group">
        <label class="control-label" for="pc-target-word">Target word</label>
        <select id="pc-target-word" class="tufte-select">
          ${availableWords.map((w) => `<option value="${esc(w)}">${esc(w)}</option>`).join("")}
        </select>
      </div>

      <div class="pc-control-group">
        <span class="control-label">Scale</span>
        <button type="button" class="sort-dir-btn ${pState.logScale ? "is-active" : ""}" id="pc-scale-btn" aria-pressed="${pState.logScale}">${pState.logScale ? "Log" : "Linear"}</button>
      </div>

      <div class="pc-control-group">
        <span class="control-label">Axes</span>
        <div class="pc-axis-toggles" id="pc-axis-toggles"></div>
      </div>

      <div class="pc-controls-meta">
        <span class="match-counter" id="pc-brush-readout"></span>
        <button type="button" class="reset-btn" id="pc-clear-brushes-btn">Clear brushes</button>
      </div>
    </div>

    <div class="pc-legend-strip" id="pc-legend-strip"></div>

    <div class="split-layout">
      <div class="pc-main-col">
        <div class="pc-chart-wrap" id="pc-chart-wrap"></div>
        <div class="pc-table-host" id="pc-table-host"></div>
      </div>
      <aside class="sidenote-panel" id="parallel-sidenote">
        <h3>Condition detail</h3>
        <p>Hover a polyline to compare values across dimensions. Click a polyline or table row to inspect the Condition spec and jump to Explore.</p>
      </aside>
    </div>
  `;

  // Sync control values
  const colorSelect = root.querySelector("#pc-color-by");
  colorSelect.value = pState.colorBy;
  colorSelect.addEventListener("change", (evt) => {
    pState.colorBy = evt.target.value;
    renderParallelView(root, ctx);
  });

  const wordSelect = root.querySelector("#pc-target-word");
  wordSelect.value = pState.targetWord;
  wordSelect.addEventListener("change", (evt) => {
    pState.targetWord = evt.target.value;
    renderParallelView(root, ctx);
  });

  const scaleBtn = root.querySelector("#pc-scale-btn");
  scaleBtn.addEventListener("click", () => {
    pState.logScale = !pState.logScale;
    renderParallelView(root, ctx);
  });

  const clearBtn = root.querySelector("#pc-clear-brushes-btn");
  clearBtn.addEventListener("click", () => {
    pState.brushes.clear();
    renderParallelView(root, ctx);
  });

  // Geometry
  const margin = { top: 46, right: 38, bottom: 26, left: 48 };
  const svgW = 920;
  const svgH = 440;
  const plotW = svgW - margin.left - margin.right;
  const plotH = svgH - margin.top - margin.bottom;

  const allSpecs = buildAxisSpecs(records, ctx, plotH);
  const visibleAxes = pState.axisOrder
    .filter((id) => !pState.hiddenAxes.has(id) && allSpecs[id])
    .map((id) => allSpecs[id]);

  // Axis visibility toggles
  const togglesHost = root.querySelector("#pc-axis-toggles");
  for (const id of pState.axisOrder) {
    const spec = allSpecs[id];
    if (!spec) continue;
    const isVisible = !pState.hiddenAxes.has(id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip-btn${isVisible ? " is-active" : ""}`;
    btn.textContent = spec.shortLabel;
    btn.title = isVisible && visibleAxes.length <= MIN_VISIBLE_AXES
      ? `At least ${MIN_VISIBLE_AXES} axes must remain visible`
      : `Toggle ${spec.label} axis`;
    btn.disabled = isVisible && visibleAxes.length <= MIN_VISIBLE_AXES;
    btn.addEventListener("click", () => {
      if (isVisible) {
        if (visibleAxes.length <= MIN_VISIBLE_AXES) return;
        pState.hiddenAxes.add(id);
        pState.brushes.delete(id);
      } else {
        pState.hiddenAxes.delete(id);
      }
      renderParallelView(root, ctx);
    });
    togglesHost.appendChild(btn);
  }

  // Color key strip
  const { getColor, legendItems } = makeColorAccessor(records, ctx);
  const legendStrip = root.querySelector("#pc-legend-strip");
  legendStrip.innerHTML = legendItems.map((item) => `
    <span class="pc-legend-item">
      <span class="pc-legend-swatch" style="background:${item.color}"></span>
      <span>${esc(item.label)}</span>
    </span>
  `).join("");

  // X scale for axes
  const xPos = new Map();
  const stepX = visibleAxes.length > 1 ? plotW / (visibleAxes.length - 1) : plotW / 2;
  visibleAxes.forEach((ax, idx) => {
    xPos.set(ax.id, visibleAxes.length > 1 ? idx * stepX : plotW / 2);
  });

  const chartWrap = root.querySelector("#pc-chart-wrap");
  const svg = d3.select(chartWrap)
    .append("svg")
    .attr("class", "tufte-svg pc-svg")
    .attr("viewBox", `0 0 ${svgW} ${svgH}`)
    .attr("width", "100%")
    .attr("role", "img")
    .attr("aria-label", `Parallel coordinates chart across ${visibleAxes.length} dimensions for ${records.length} conditions`);

  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  const lineGen = d3.line().defined((p) => p !== null && Number.isFinite(p[0]) && Number.isFinite(p[1]));
  const computePath = (rec) => {
    const pts = visibleAxes.map((ax) => {
      const val = getAxisValue(rec, ax.id);
      if (val == null) return null;
      const y = ax.scale(val);
      const x = xPos.get(ax.id);
      return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
    });
    return lineGen(pts) || "";
  };

  // Lines layer (+ wider transparent hit targets behind lines for touch tapping)
  const hitLinesG = g.append("g").attr("class", "pc-lines-hit");
  const hitPaths = hitLinesG.selectAll("path.pc-line-hit")
    .data(records, (d) => d.condition_id)
    .join("path")
    .attr("class", "pc-line-hit")
    .attr("d", computePath)
    .attr("fill", "none")
    .attr("stroke", "transparent")
    .attr("stroke-width", 14)
    .attr("stroke-linecap", "round")
    .attr("stroke-linejoin", "round")
    .style("cursor", "pointer");

  const linesG = g.append("g").attr("class", "pc-lines");
  const paths = linesG.selectAll("path.pc-line")
    .data(records, (d) => d.condition_id)
    .join("path")
    .attr("class", "pc-line")
    .attr("d", computePath)
    .attr("fill", "none")
    .attr("stroke", (d) => getColor(d))
    .attr("stroke-width", 1.35)
    .attr("stroke-linecap", "round")
    .attr("stroke-linejoin", "round");

  const sidenotePanel = root.querySelector("#parallel-sidenote");
  const tableHost = root.querySelector("#pc-table-host");
  const readoutEl = root.querySelector("#pc-brush-readout");

  const openRecordDetail = (rec) => {
    if (ctx.isMobileSheetViewport && ctx.isMobileSheetViewport() && ctx.openMobileSheet) {
      ctx.openMobileSheet(
        (bodyEl) =>
          ctx.renderConditionSidenote(bodyEl, rec.row, {
            showViewInExplore: true,
            onViewInExplore: (r) => {
              if (ctx.closeMobileSheet) ctx.closeMobileSheet({ clearSelection: false });
              if (ctx.onViewInExplore) ctx.onViewInExplore(r);
            },
          }),
        {
          onDismiss: () => {
            pState.selectedConditionId = null;
            updateHighlightState();
          },
        }
      );
      return;
    }
    ctx.renderConditionSidenote(sidenotePanel, rec.row, {
      showViewInExplore: true,
      onViewInExplore: ctx.onViewInExplore,
    });
  };

  const selectRecord = (rec) => {
    pState.selectedConditionId = rec.condition_id;
    openRecordDetail(rec);
    updateHighlightState();
    tableHost.querySelectorAll("tr.pc-summary-row").forEach((tr) => {
      tr.classList.toggle("is-selected", tr.dataset.cid === rec.condition_id);
    });
  };

  const updateHighlightState = () => {
    const brushedRecords = records.filter((r) => isRecordBrushed(r, visibleAxes));
    const brushedIds = new Set(brushedRecords.map((r) => r.condition_id));
    const hasBrush = pState.brushes.size > 0;

    readoutEl.textContent = hasBrush
      ? `Brushed ${brushedRecords.length} / ${records.length} conditions`
      : `${records.length} conditions`;
    clearBtn.disabled = !hasBrush;

    paths
      .classed("is-dimmed", (d) => hasBrush && !brushedIds.has(d.condition_id))
      .classed("is-selected", (d) => d.condition_id === pState.selectedConditionId)
      .attr("stroke-width", (d) => (d.condition_id === pState.selectedConditionId ? 2.6 : 1.35))
      .attr("opacity", (d) => {
        if (d.condition_id === pState.selectedConditionId) return 1;
        if (hasBrush && !brushedIds.has(d.condition_id)) return 0.08;
        return 0.72;
      });

    paths.filter((d) => d.condition_id === pState.selectedConditionId).raise();
    renderSummaryTable(tableHost, brushedRecords, pState.targetWord, ctx, selectRecord);
  };

  paths
    .on("mousemove", function (evt, d) {
      d3.select(this).raise().classed("is-hovered", true).attr("stroke-width", 2.6).attr("opacity", 1);
      ctx.showTooltip(evt, formatRecordTooltip(d, visibleAxes));
    })
    .on("mouseleave", function (evt, d) {
      d3.select(this).classed("is-hovered", false);
      ctx.hideTooltip();
      updateHighlightState();
    })
    .on("click", (evt, d) => {
      selectRecord(d);
    });

  hitPaths.on("click", (evt, d) => {
    selectRecord(d);
  });

  // Restore sidenote after axes & updateHighlightState are initialized below

  // Axes layer
  const axesG = g.append("g").attr("class", "pc-axes");
  const axisGroups = axesG.selectAll("g.pc-axis")
    .data(visibleAxes, (d) => d.id)
    .join("g")
    .attr("class", "pc-axis")
    .attr("transform", (d) => `translate(${xPos.get(d.id)},0)`);

  axisGroups.each(function (axis) {
    const axG = d3.select(this);

    // Axis ticks & spine
    let d3Axis = d3.axisLeft(axis.scale);
    if (axis.type === "numeric") {
      if (axis.isLoggable && pState.logScale) {
        d3Axis.ticks(5, axis.id === "cost_usd" ? "$.1g" : "~s");
      } else if (axis.id === "word_pct" || axis.id === "one_word_pct") {
        d3Axis.ticks(5).tickFormat((v) => `${v}%`);
      } else if (axis.id === "cost_usd") {
        d3Axis.ticks(5).tickFormat((v) => formatCostMed(v));
      } else {
        d3Axis.ticks(5, "~s");
      }
    }
    const tickG = axG.append("g").attr("class", "pc-axis-ticks").call(d3Axis);
    tickG.selectAll("text")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("fill", "var(--tufte-text-secondary)");
    tickG.selectAll("line, path")
      .style("stroke", "var(--tufte-rule)");

    // Draggable header + invert toggle
    const headerG = axG.append("g")
      .attr("class", "pc-axis-header")
      .attr("transform", "translate(0,-14)")
      .style("cursor", "grab");

    headerG.append("text")
      .attr("x", 0)
      .attr("y", -12)
      .attr("text-anchor", "middle")
      .attr("class", "pc-axis-title")
      .text(axis.label);

    const inv = pState.invertedAxes.has(axis.id);
    const invBtn = headerG.append("g")
      .attr("class", "pc-invert-btn")
      .attr("transform", "translate(0,-1)")
      .style("cursor", "pointer")
      .on("click", (evt) => {
        evt.stopPropagation();
        if (pState.invertedAxes.has(axis.id)) pState.invertedAxes.delete(axis.id);
        else pState.invertedAxes.add(axis.id);
        renderParallelView(root, ctx);
      });

    invBtn.append("rect")
      .attr("x", -14)
      .attr("y", -9)
      .attr("width", 28)
      .attr("height", 14)
      .attr("rx", 2)
      .attr("fill", "transparent");
    invBtn.append("text")
      .attr("x", 0)
      .attr("y", 1)
      .attr("text-anchor", "middle")
      .attr("class", `pc-invert-glyph${inv ? " is-inverted" : ""}`)
      .text(inv ? "↑ inv" : "↓");

    // Drag header horizontally to reorder axes
    const drag = d3.drag()
      .container(() => g.node())
      .on("start", function () {
        d3.select(this).style("cursor", "grabbing");
        axG.raise();
      })
      .on("drag", function (evt) {
        const clampedX = Math.max(0, Math.min(plotW, evt.x));
        xPos.set(axis.id, clampedX);
        visibleAxes.sort((a, b) => xPos.get(a.id) - xPos.get(b.id));
        visibleAxes.forEach((ax, idx) => {
          if (ax.id !== axis.id) {
            xPos.set(ax.id, visibleAxes.length > 1 ? idx * stepX : plotW / 2);
          }
        });
        axisGroups.attr("transform", (d) => `translate(${xPos.get(d.id)},0)`);
        paths.attr("d", computePath);
        hitPaths.attr("d", computePath);
      })
      .on("end", function () {
        d3.select(this).style("cursor", "grab");
        const newVisibleOrder = visibleAxes.map((a) => a.id);
        let vi = 0;
        pState.axisOrder = pState.axisOrder.map((id) =>
          pState.hiddenAxes.has(id) ? id : newVisibleOrder[vi++],
        );
        renderParallelView(root, ctx);
      });
    headerG.call(drag);

    // Vertical brush on this axis
    const brush = d3.brushY()
      .extent([[-10, 0], [10, plotH]])
      .on("brush end", (evt) => {
        if (!evt.sourceEvent) return;
        if (!evt.selection || evt.selection[1] - evt.selection[0] < 2) {
          pState.brushes.delete(axis.id);
        } else {
          const [py0, py1] = evt.selection;
          if (axis.type === "point") {
            const matched = axis.scale.domain().filter((cat) => {
              const py = axis.scale(cat);
              return py >= py0 - 2 && py <= py1 + 2;
            });
            if (matched.length > 0) {
              pState.brushes.set(axis.id, { type: "set", values: new Set(matched) });
            } else {
              pState.brushes.delete(axis.id);
            }
          } else {
            const v0 = axis.scale.invert(py0);
            const v1 = axis.scale.invert(py1);
            pState.brushes.set(axis.id, {
              type: "range",
              range: [Math.min(v0, v1), Math.max(v0, v1)],
            });
          }
        }
        updateHighlightState();
      });

    const brushG = axG.append("g").attr("class", "brush pc-brush").call(brush);
    const existingBrush = pState.brushes.get(axis.id);
    if (existingBrush) {
      if (existingBrush.type === "range") {
        const yA = axis.scale(existingBrush.range[0]);
        const yB = axis.scale(existingBrush.range[1]);
        const lo = Math.max(0, Math.min(yA, yB));
        const hi = Math.min(plotH, Math.max(yA, yB));
        if (Number.isFinite(lo) && Number.isFinite(hi) && hi - lo >= 2) {
          brushG.call(brush.move, [lo, hi]);
        }
      } else if (existingBrush.type === "set") {
        const ys = Array.from(existingBrush.values)
          .map((v) => axis.scale(v))
          .filter(Number.isFinite);
        if (ys.length > 0) {
          const lo = Math.max(0, Math.min(...ys) - 6);
          const hi = Math.min(plotH, Math.max(...ys) + 6);
          brushG.call(brush.move, [lo, hi]);
        }
      }
    }
  });

  updateHighlightState();

  if (pState.selectedConditionId) {
    const prevRec = records.find((r) => r.condition_id === pState.selectedConditionId);
    if (prevRec) {
      openRecordDetail(prevRec);
    } else if (ctx.isMobileSheetViewport && ctx.isMobileSheetViewport() && ctx.isMobileSheetOpen?.() && ctx.closeMobileSheet) {
      ctx.closeMobileSheet({ clearSelection: false });
    }
  } else if (ctx.isMobileSheetViewport && ctx.isMobileSheetViewport() && ctx.isMobileSheetOpen?.() && ctx.closeMobileSheet) {
    ctx.closeMobileSheet({ clearSelection: false });
  }
}
