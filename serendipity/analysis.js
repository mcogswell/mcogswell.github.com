/* global d3 */

import {
  closeMobileSheet,
  escapeHtml,
  formatCostCompact,
  formatTokCompact,
  getLabColorMap,
  hideTooltip,
  isDarkMode,
  isMobileSheetOpen,
  isMobileSheetViewport,
  renderTrialsListHtml,
  resetFilters,
  openMobileSheet,
  showTooltip,
  state,
} from "./shared.js";

const X_AXIS_META = {
  reasoning_tokens: { label: "Reasoning tokens", unit: "tok", nullLabel: "no token data" },
  total_tokens: { label: "Total tokens", unit: "tok", nullLabel: "no token data" },
  cost_usd: { label: "Cost (USD)", unit: "usd", nullLabel: "no cost data" },
};

export function formatXValue(field, val) {
  if (val == null || Number.isNaN(val)) return "—";
  return field === "cost_usd" ? formatCostCompact(val) : formatTokCompact(val);
}

/**
 * Wilson score 95% confidence interval for a binomial proportion.
 */
export function wilsonInterval(successes, n, z = 1.959963984540054) {
  if (!n || n <= 0) return { p: 0, lower: 0, upper: 0 };
  const p = successes / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom;
  return {
    p,
    lower: Math.max(0, center - half),
    upper: Math.min(1, center + half),
  };
}

/**
 * Compute median of a numeric array (null if no non-null values).
 */
export function computeMedian(values) {
  const nums = values.filter((v) => v != null && !Number.isNaN(v)).sort((a, b) => a - b);
  if (nums.length === 0) return null;
  const mid = Math.floor(nums.length / 2);
  return nums.length % 2 === 1 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
}

/**
 * Bin filtered Trials along xField and compute Wilson 95% CI per non-empty bin.
 */
export function binTrialsForTrend(trials, xField, yPredicate, isLog, maxPositiveBins = 7) {
  const valid = trials.filter((t) => t[xField] != null && !Number.isNaN(t[xField]));
  if (valid.length === 0) return [];

  const bins = [];
  const hasZeroSplit = xField === "reasoning_tokens";
  const zeroTrials = hasZeroSplit ? valid.filter((t) => t[xField] === 0) : [];
  const posTrials = hasZeroSplit ? valid.filter((t) => t[xField] > 0) : valid;

  if (zeroTrials.length > 0) {
    const k = zeroTrials.filter(yPredicate).length;
    const ci = wilsonInterval(k, zeroTrials.length);
    bins.push({
      isZero: true,
      x0: 0,
      x1: 0,
      xMid: 0,
      n: zeroTrials.length,
      k,
      ...ci,
    });
  }

  if (posTrials.length > 0) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (const t of posTrials) {
      const v = t[xField];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }

    if (minV === maxV) {
      const k = posTrials.filter(yPredicate).length;
      const ci = wilsonInterval(k, posTrials.length);
      bins.push({
        isZero: false,
        x0: minV,
        x1: maxV,
        xMid: minV,
        n: posTrials.length,
        k,
        ...ci,
      });
    } else {
      const useLogEdges = isLog && minV > 0;
      const numBins = Math.min(maxPositiveBins, Math.max(3, Math.round(Math.sqrt(posTrials.length / 2))));
      const edges = [];
      if (useLogEdges) {
        const logMin = Math.log10(minV);
        const logMax = Math.log10(maxV);
        for (let i = 0; i <= numBins; i += 1) {
          edges.push(10 ** (logMin + ((logMax - logMin) * i) / numBins));
        }
      } else {
        for (let i = 0; i <= numBins; i += 1) {
          edges.push(minV + ((maxV - minV) * i) / numBins);
        }
      }

      const buckets = Array.from({ length: numBins }, () => []);
      for (const t of posTrials) {
        const v = t[xField];
        let idx;
        if (useLogEdges) {
          const frac = (Math.log10(v) - Math.log10(minV)) / (Math.log10(maxV) - Math.log10(minV));
          idx = Math.min(numBins - 1, Math.max(0, Math.floor(frac * numBins)));
        } else {
          const frac = (v - minV) / (maxV - minV);
          idx = Math.min(numBins - 1, Math.max(0, Math.floor(frac * numBins)));
        }
        buckets[idx].push(t);
      }

      for (let i = 0; i < numBins; i += 1) {
        const bt = buckets[i];
        if (bt.length === 0) continue;
        const x0 = edges[i];
        const x1 = edges[i + 1];
        const xMid = useLogEdges ? Math.sqrt(x0 * x1) : (x0 + x1) / 2;
        const k = bt.filter(yPredicate).length;
        const ci = wilsonInterval(k, bt.length);
        bins.push({
          isZero: false,
          x0,
          x1,
          xMid,
          n: bt.length,
          k,
          ...ci,
        });
      }
    }
  }

  return bins;
}

export function resolveYAxisOptions(view) {
  const wordCols = (view.columns || []).filter((c) => c.kind === "word");
  const options = wordCols.map((c) => ({
    value: c.key,
    label: `% ${c.label}`,
    word: c.label,
  }));
  options.push({
    value: "__one_word__",
    label: "% 1-word compliance",
    word: null,
  });

  const hasCurrent = options.some((o) => o.value === state.analysis.yAxis);
  if (!hasCurrent) {
    const hasSerendipity = options.some((o) => o.value === "word:serendipity");
    if (hasSerendipity) {
      state.analysis.yAxis = "word:serendipity";
    } else if (wordCols.length > 0) {
      state.analysis.yAxis = wordCols[0].key;
    } else {
      state.analysis.yAxis = "__one_word__";
    }
  }
  return options;
}

export function syncAnalysisControls(view) {
  const xSelect = document.getElementById("analysis-x-axis");
  const ySelect = document.getElementById("analysis-y-axis");
  const scaleBtn = document.getElementById("analysis-scale-btn");
  const trajBtn = document.getElementById("analysis-traj-btn");
  const trendBtn = document.getElementById("analysis-trend-btn");

  if (xSelect) xSelect.value = state.analysis.xAxis;

  if (ySelect && view) {
    const options = resolveYAxisOptions(view);
    ySelect.innerHTML = options
      .map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`)
      .join("");
    ySelect.value = state.analysis.yAxis;
  }

  if (scaleBtn) {
    scaleBtn.classList.toggle("is-active", state.analysis.logScale);
    scaleBtn.setAttribute("aria-pressed", String(state.analysis.logScale));
    scaleBtn.textContent = state.analysis.logScale ? "Log" : "Linear";
  }
  if (trajBtn) {
    trajBtn.classList.toggle("is-active", state.analysis.showTrajectories);
    trajBtn.setAttribute("aria-pressed", String(state.analysis.showTrajectories));
  }
  if (trendBtn) {
    trendBtn.classList.toggle("is-active", state.analysis.showPooledTrend);
    trendBtn.setAttribute("aria-pressed", String(state.analysis.showPooledTrend));
  }
}

function buildConditionBreakdownHtml(row) {
  const counts = new Map();
  for (const t of row._filteredTrials) {
    const label = t.word ? t.word : `[${t.exception || "unknown"}]`;
    const isWord = Boolean(t.word);
    const prev = counts.get(label) || { label, count: 0, isWord };
    prev.count += 1;
    counts.set(label, prev);
  }
  const items = Array.from(counts.values()).sort(
    (a, b) => b.count - a.count || a.label.localeCompare(b.label)
  );
  return `
    <div class="analysis-breakdown">
      ${items
        .map((it) => {
          const pct = Math.round((it.count / row.trial_count) * 100);
          return `<span class="breakdown-pill ${it.isWord ? "" : "is-exc"}">${escapeHtml(
            it.label
          )} <strong>${it.count}</strong> (${pct}%)</span>`;
        })
        .join("")}
    </div>
  `;
}

function renderAnalysisSidenoteContent(panel, pt, xField, yMeta, onViewInExplore) {
  if (!panel) return;
  const { row, xMin, xMed, xMax, yCount, yRate } = pt;
  const yPct = Math.round(yRate * 100);
  const oneWordPct = Math.round(row.one_word_rate * 100);
  const xLabel = X_AXIS_META[xField].label;
  const condJson = JSON.stringify(row.condition || {}, null, 2);

  panel.innerHTML = `
    <h3>${escapeHtml(row.display_name)}</h3>
    <p class="sidenote-meta">${escapeHtml(row.model)}</p>
    <div class="analysis-sidenote-stats">
      <div><span class="muted">${escapeHtml(xLabel)}:</span> <strong>${escapeHtml(
    formatXValue(xField, xMed)
  )}</strong> (${escapeHtml(formatXValue(xField, xMin))}–${escapeHtml(formatXValue(xField, xMax))})</div>
      <div><span class="muted">${escapeHtml(yMeta.label)}:</span> <strong>${yCount}/${
    row.trial_count
  } (${yPct}%)</strong></div>
      <div><span class="muted">1-word compliance:</span> ${row.one_word_count}/${
    row.trial_count
  } (${oneWordPct}%)</div>
    </div>
    <div style="margin: 0.6rem 0 0.75rem;">
      <button type="button" class="reset-btn" id="view-in-explore-btn">View in Explore</button>
    </div>
    <div class="sidenote-section-label">Outcomes</div>
    ${buildConditionBreakdownHtml(row)}
    <details class="condition-details">
      <summary>Condition spec (<code>${escapeHtml(row.model)}</code>)</summary>
      <pre class="condition-spec">${escapeHtml(condJson)}</pre>
    </details>
    <div style="margin-top:0.75rem;">
      ${renderTrialsListHtml(row._filteredTrials)}
    </div>
  `;

  const btn = panel.querySelector("#view-in-explore-btn");
  if (btn && onViewInExplore) {
    btn.addEventListener("click", () => onViewInExplore(row.model));
  }
}

function showAnalysisSidenote(pt, xField, yMeta, onViewInExplore, { onClearSelection = null } = {}) {
  state.analysis.selectedConditionId = pt.row.condition_id;
  if (isMobileSheetViewport()) {
    openMobileSheet(
      (bodyEl) =>
        renderAnalysisSidenoteContent(bodyEl, pt, xField, yMeta, (model) => {
          closeMobileSheet({ clearSelection: false });
          if (onViewInExplore) onViewInExplore(model);
        }),
      {
        onDismiss: () => {
          state.analysis.selectedConditionId = null;
          if (typeof onClearSelection === "function") onClearSelection();
        },
      }
    );
    return;
  }
  const panel = document.getElementById("analysis-sidenote");
  renderAnalysisSidenoteContent(panel, pt, xField, yMeta, onViewInExplore);
}

export function renderAnalysis(view, { onReset, onViewInExplore }) {
  const root = document.getElementById("analysis-root");
  if (!root) return;
  root.innerHTML = "";

  syncAnalysisControls(view);

  if (view.totals.trial_count === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <p>No matching Trials for the current filter selection.</p>
      <button type="button" class="reset-btn" id="analysis-empty-reset-btn">Reset filters</button>
    `;
    root.appendChild(empty);
    document
      .getElementById("analysis-empty-reset-btn")
      .addEventListener("click", () => resetFilters(onReset));
    return;
  }

  const xField = state.analysis.xAxis;
  const xMeta = X_AXIS_META[xField];
  const yOptions = resolveYAxisOptions(view);
  const yMeta = yOptions.find((o) => o.value === state.analysis.yAxis) || yOptions[0];
  const yPredicate = yMeta.word ? (t) => t.word === yMeta.word : (t) => Boolean(t.word);

  const points = [];
  let excludedCount = 0;
  const allFilteredTrials = [];

  for (const row of view.rows) {
    for (const t of row._filteredTrials) allFilteredTrials.push(t);
    const xVals = row._filteredTrials
      .map((t) => t[xField])
      .filter((v) => v != null && !Number.isNaN(v))
      .sort((a, b) => a - b);
    if (xVals.length === 0) {
      excludedCount += 1;
      continue;
    }
    const xMin = xVals[0];
    const xMax = xVals[xVals.length - 1];
    const xMed = computeMedian(xVals);
    const yCount = row._filteredTrials.filter(yPredicate).length;
    const yRate = yCount / row.trial_count;
    points.push({
      row,
      xMin,
      xMed,
      xMax,
      yCount,
      yRate,
    });
  }

  const dark = isDarkMode();
  const labColors = getLabColorMap(
    points.map((p) => p.row._lab),
    dark
  );

  // Meta & Lab legend bar
  const metaBar = document.createElement("div");
  metaBar.className = "analysis-meta-bar";
  const labsHtml = Array.from(labColors.entries())
    .map(([lab, color]) => {
      const isPinned = state.analysis.pinnedLab === lab;
      const isDimmed = state.analysis.pinnedLab && !isPinned;
      const cls = `lab-legend-item${isPinned ? " is-active" : ""}${isDimmed ? " is-dimmed" : ""}`;
      return `
      <button type="button" class="${cls}" data-lab="${escapeHtml(lab)}" aria-pressed="${isPinned}">
        <span class="lab-swatch" style="background:${color};"></span>
        <span>${escapeHtml(lab)}</span>
      </button>
    `;
    })
    .join("");
  const excludedHtml =
    excludedCount > 0
      ? `<span class="analysis-excluded">${excludedCount} excluded (${escapeHtml(xMeta.nullLabel)})</span>`
      : "";
  metaBar.innerHTML = `
    <div class="lab-legend" id="analysis-lab-legend">${labsHtml}</div>
    <div class="analysis-meta-right">${excludedHtml}</div>
  `;
  root.appendChild(metaBar);

  if (points.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `<p>All ${excludedCount} matching Conditions have no ${escapeHtml(
      xMeta.label.toLowerCase()
    )} data.</p>`;
    root.appendChild(empty);
    return;
  }

  const splitLayout = document.createElement("div");
  splitLayout.className = "split-layout";
  splitLayout.innerHTML = `
    <div class="analysis-chart-wrap" id="analysis-chart-wrap"></div>
    <aside class="sidenote-panel" id="analysis-sidenote">
      <h3>Condition detail</h3>
      <p>Click any Condition point to inspect its metrics, word/exception breakdown, Condition spec, and filtered Trials. Hover to trace within-model trajectories and min–max X range.</p>
    </aside>
  `;
  root.appendChild(splitLayout);

  const chartHost = document.getElementById("analysis-chart-wrap");
  const totalW = 760;
  const totalH = 460;
  const margin = { top: 24, right: 32, bottom: 52, left: 60 };
  const plotW = totalW - margin.left - margin.right;
  const plotH = totalH - margin.top - margin.bottom;

  const xValues = points.map((p) => p.xMed);
  const rawMin = d3.min(xValues);
  const rawMax = d3.max(xValues);
  const hasZero = rawMin === 0;
  const posValues = xValues.filter((v) => v > 0);
  const posMin = posValues.length > 0 ? d3.min(posValues) : xField === "cost_usd" ? 0.0001 : 1;

  let xScale;
  let domMin;
  let domMax;
  if (state.analysis.logScale) {
    if (hasZero) {
      const symlogC = xField === "cost_usd" ? posMin : 10;
      domMin = 0;
      domMax = Math.max(symlogC, rawMax);
      xScale = d3.scaleSymlog().constant(symlogC).domain([domMin, domMax]).range([0, plotW]);
    } else {
      domMin = rawMin;
      domMax = rawMax === rawMin ? rawMin * 2 : rawMax;
      xScale = d3.scaleLog().domain([domMin, domMax]).range([0, plotW]);
    }
  } else {
    domMin = rawMin === 0 ? 0 : rawMin;
    domMax = rawMax === domMin ? domMin + 1 : rawMax;
    xScale = d3.scaleLinear().domain([domMin, domMax]).range([0, plotW]);
  }

  const yScale = d3.scaleLinear().domain([0, 1]).range([plotH, 0]);

  const svg = d3
    .select(chartHost)
    .append("svg")
    .attr("class", "tufte-svg analysis-svg")
    .attr("viewBox", `0 0 ${totalW} ${totalH}`)
    .attr("preserveAspectRatio", "xMidYMid meet");

  const defs = svg.append("defs");
  defs
    .append("clipPath")
    .attr("id", "analysis-plot-clip")
    .append("rect")
    .attr("x", -8)
    .attr("y", -8)
    .attr("width", plotW + 16)
    .attr("height", plotH + 16);

  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  // Subtle horizontal gridlines at 25% intervals
  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  g.selectAll("line.grid-y")
    .data(yTicks)
    .join("line")
    .attr("class", "grid-y")
    .attr("x1", 0)
    .attr("x2", plotW)
    .attr("y1", (d) => yScale(d))
    .attr("y2", (d) => yScale(d))
    .attr("stroke", "var(--tufte-grid)")
    .attr("stroke-width", 1);

  // Range-frame Y axis
  const yAxisX = -8;
  g.append("line")
    .attr("x1", yAxisX)
    .attr("x2", yAxisX)
    .attr("y1", yScale(0))
    .attr("y2", yScale(1))
    .attr("stroke", "var(--tufte-rule)")
    .attr("stroke-width", 0.9);

  yTicks.forEach((tv) => {
    const ty = yScale(tv);
    g.append("line")
      .attr("x1", yAxisX - 4)
      .attr("x2", yAxisX)
      .attr("y1", ty)
      .attr("y2", ty)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.8);
    g.append("text")
      .attr("x", yAxisX - 7)
      .attr("y", ty)
      .attr("dy", "0.32em")
      .attr("text-anchor", "end")
      .attr("class", "direct-label muted axis-tick-label")
      .text(`${Math.round(tv * 100)}%`);
  });

  g.append("text")
    .attr("transform", `translate(${-46},${plotH / 2}) rotate(-90)`)
    .attr("text-anchor", "middle")
    .attr("class", "direct-label muted axis-title")
    .text(yMeta.label);

  // Range-frame X axis
  const xAxisY = plotH + 8;
  g.append("line")
    .attr("x1", xScale(domMin))
    .attr("x2", xScale(domMax))
    .attr("y1", xAxisY)
    .attr("y2", xAxisY)
    .attr("stroke", "var(--tufte-rule)")
    .attr("stroke-width", 0.9);

  let xTickVals;
  if (state.analysis.logScale) {
    if (xField === "cost_usd") {
      const candidates = [0, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10];
      xTickVals = candidates.filter((v) => v >= domMin && v <= domMax);
      if (xTickVals.length < 2) xTickVals = [domMin, domMax];
    } else {
      const candidates = [0, 1, 10, 100, 1000, 10000, 100000];
      xTickVals = candidates.filter((v) => v >= domMin && v <= domMax);
      if (domMin > 0 && !xTickVals.includes(domMin)) xTickVals.unshift(domMin);
      if (!xTickVals.includes(domMax)) xTickVals.push(domMax);
    }
  } else {
    xTickVals = d3.ticks(domMin, domMax, 5);
    if (!xTickVals.includes(domMin)) xTickVals.unshift(domMin);
  }

  // Filter overlapping X tick labels
  const placedTicks = [];
  for (const tv of xTickVals) {
    const tx = xScale(tv);
    if (placedTicks.length === 0 || Math.abs(tx - placedTicks[placedTicks.length - 1].tx) >= 34) {
      placedTicks.push({ tv, tx });
    }
  }

  placedTicks.forEach(({ tv, tx }) => {
    g.append("line")
      .attr("x1", tx)
      .attr("x2", tx)
      .attr("y1", xAxisY)
      .attr("y2", xAxisY + 4)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.8);
    g.append("text")
      .attr("x", tx)
      .attr("y", xAxisY + 15)
      .attr("text-anchor", "middle")
      .attr("class", "direct-label muted axis-tick-label")
      .text(formatXValue(xField, tv));
  });

  g.append("text")
    .attr("x", plotW / 2)
    .attr("y", plotH + 42)
    .attr("text-anchor", "middle")
    .attr("class", "direct-label muted axis-title")
    .text(`${xMeta.label} (${state.analysis.logScale ? (hasZero ? "symlog" : "log") : "linear"})`);

  const plotArea = g.append("g").attr("clip-path", "url(#analysis-plot-clip)");

  // Within-model trajectories
  const byModel = d3.group(points, (p) => p.row.model);
  const trajData = [];
  for (const [model, pts] of byModel.entries()) {
    if (pts.length < 2) continue;
    const sorted = pts
      .slice()
      .sort((a, b) => a.xMed - b.xMed || a.row.display_name.localeCompare(b.row.display_name));
    trajData.push({ model, lab: sorted[0].row._lab, pts: sorted });
  }

  const lineGen = d3
    .line()
    .x((p) => xScale(p.xMed))
    .y((p) => yScale(p.yRate));

  const trajPaths = plotArea
    .append("g")
    .attr("class", "trajectories-layer")
    .selectAll("path.model-traj")
    .data(state.analysis.showTrajectories ? trajData : [])
    .join("path")
    .attr("class", "model-traj")
    .attr("fill", "none")
    .attr("stroke", (d) => labColors.get(d.lab))
    .attr("stroke-width", 1.3)
    .attr("stroke-opacity", 0.35)
    .attr("d", (d) => lineGen(d.pts));

  // Pooled Trend Overlay (Trial-level binned Wilson 95% CI)
  if (state.analysis.showPooledTrend) {
    const bins = binTrialsForTrend(
      allFilteredTrials,
      xField,
      yPredicate,
      state.analysis.logScale
    );
    const trendG = plotArea.append("g").attr("class", "pooled-trend-layer");
    if (bins.length > 1) {
      const trendLine = d3
        .line()
        .x((b) => xScale(b.xMid))
        .y((b) => yScale(b.p));
      trendG
        .append("path")
        .datum(bins)
        .attr("fill", "none")
        .attr("stroke", "var(--tufte-accent)")
        .attr("stroke-width", 1.7)
        .attr("stroke-dasharray", "4 2")
        .attr("stroke-opacity", 0.85)
        .attr("d", trendLine);
    }

    const binGs = trendG
      .selectAll("g.trend-bin")
      .data(bins)
      .join("g")
      .attr("class", "trend-bin")
      .style("cursor", "default");

    binGs
      .append("line")
      .attr("x1", (b) => xScale(b.xMid))
      .attr("x2", (b) => xScale(b.xMid))
      .attr("y1", (b) => yScale(b.upper))
      .attr("y2", (b) => yScale(b.lower))
      .attr("stroke", "var(--tufte-accent)")
      .attr("stroke-width", 1.3)
      .attr("stroke-opacity", 0.75);

    binGs
      .append("line")
      .attr("x1", (b) => xScale(b.xMid) - 3.5)
      .attr("x2", (b) => xScale(b.xMid) + 3.5)
      .attr("y1", (b) => yScale(b.upper))
      .attr("y2", (b) => yScale(b.upper))
      .attr("stroke", "var(--tufte-accent)")
      .attr("stroke-width", 1.1)
      .attr("stroke-opacity", 0.75);

    binGs
      .append("line")
      .attr("x1", (b) => xScale(b.xMid) - 3.5)
      .attr("x2", (b) => xScale(b.xMid) + 3.5)
      .attr("y1", (b) => yScale(b.lower))
      .attr("y2", (b) => yScale(b.lower))
      .attr("stroke", "var(--tufte-accent)")
      .attr("stroke-width", 1.1)
      .attr("stroke-opacity", 0.75);

    binGs
      .append("rect")
      .attr("x", (b) => xScale(b.xMid) - 3)
      .attr("y", (b) => yScale(b.p) - 3)
      .attr("width", 6)
      .attr("height", 6)
      .attr("transform", (b) => `rotate(45 ${xScale(b.xMid)} ${yScale(b.p)})`)
      .attr("fill", "var(--tufte-bg)")
      .attr("stroke", "var(--tufte-accent)")
      .attr("stroke-width", 1.5);

    binGs
      .append("circle")
      .attr("cx", (b) => xScale(b.xMid))
      .attr("cy", (b) => yScale(b.p))
      .attr("r", 9)
      .attr("fill", "transparent")
      .on("mousemove", (evt, b) => {
        const rangeStr = b.isZero
          ? "0"
          : `${formatXValue(xField, b.x0)} – ${formatXValue(xField, b.x1)}`;
        const rateStr = `${b.k}/${b.n} (${(b.p * 100).toFixed(1)}%)`;
        const ciStr = `${(b.lower * 100).toFixed(1)}% – ${(b.upper * 100).toFixed(1)}%`;
        showTooltip(
          evt,
          `Pooled bin: ${rangeStr}\nn = ${b.n} trials\n${yMeta.label}: ${rateStr}\n95% Wilson CI: ${ciStr}`
        );
      })
      .on("mouseleave", hideTooltip);
  }

  // Hover min-max X whisker layer
  const whiskerG = plotArea.append("g").attr("class", "hover-whisker-layer").style("pointer-events", "none");

  // Condition points (transparent hit targets behind visible dots for comfortable touch tapping)
  const hitDots = plotArea
    .append("g")
    .attr("class", "points-hit-layer")
    .selectAll("circle.cond-dot-hit")
    .data(points)
    .join("circle")
    .attr("class", "cond-dot-hit")
    .attr("cx", (p) => xScale(p.xMed))
    .attr("cy", (p) => yScale(p.yRate))
    .attr("r", 14)
    .attr("fill", "transparent")
    .style("cursor", "pointer");

  const dots = plotArea
    .append("g")
    .attr("class", "points-layer")
    .selectAll("circle.cond-dot")
    .data(points)
    .join("circle")
    .attr("class", "cond-dot")
    .attr("cx", (p) => xScale(p.xMed))
    .attr("cy", (p) => yScale(p.yRate))
    .attr("r", (p) => (p.row.condition_id === state.analysis.selectedConditionId ? 5.8 : 4.4))
    .attr("fill", (p) => labColors.get(p.row._lab))
    .attr("fill-opacity", 0.88)
    .attr("stroke", (p) =>
      p.row.condition_id === state.analysis.selectedConditionId
        ? "var(--tufte-text)"
        : "var(--tufte-bg)"
    )
    .attr("stroke-width", (p) =>
      p.row.condition_id === state.analysis.selectedConditionId ? 1.8 : 1
    )
    .style("cursor", "pointer");

  const syncDotSelectionUI = () => {
    dots
      .attr("r", (d) => (d.row.condition_id === state.analysis.selectedConditionId ? 5.8 : 4.4))
      .attr("stroke", (d) =>
        d.row.condition_id === state.analysis.selectedConditionId
          ? "var(--tufte-text)"
          : "var(--tufte-bg)"
      )
      .attr("stroke-width", (d) =>
        d.row.condition_id === state.analysis.selectedConditionId ? 1.8 : 1
      );
  };

  const selectPoint = (p) => {
    state.analysis.selectedConditionId = p.row.condition_id;
    syncDotSelectionUI();
    showAnalysisSidenote(p, xField, yMeta, onViewInExplore, {
      onClearSelection: syncDotSelectionUI,
    });
  };

  function highlightModel(targetModel) {
    if (!targetModel) {
      trajPaths.attr("stroke-opacity", 0.35).attr("stroke-width", 1.3);
      dots.attr("fill-opacity", 0.88);
      whiskerG.selectAll("*").remove();
      return;
    }
    trajPaths
      .attr("stroke-opacity", (d) => (d.model === targetModel ? 0.92 : 0.08))
      .attr("stroke-width", (d) => (d.model === targetModel ? 2.2 : 1));
    dots.attr("fill-opacity", (p) => (p.row.model === targetModel ? 1 : 0.16));
  }

  function highlightLab(targetLab) {
    if (!targetLab) {
      highlightModel(null);
      return;
    }
    trajPaths
      .attr("stroke-opacity", (d) => (d.lab === targetLab ? 0.78 : 0.07))
      .attr("stroke-width", (d) => (d.lab === targetLab ? 1.8 : 1));
    dots.attr("fill-opacity", (p) => (p.row._lab === targetLab ? 0.95 : 0.14));
  }

  dots
    .on("mousemove", (evt, p) => {
      highlightModel(p.row.model);
      whiskerG.selectAll("*").remove();
      const yPos = yScale(p.yRate);
      const x1 = xScale(p.xMin);
      const x2 = xScale(p.xMax);
      const color = labColors.get(p.row._lab);
      whiskerG
        .append("line")
        .attr("x1", x1)
        .attr("x2", x2)
        .attr("y1", yPos)
        .attr("y2", yPos)
        .attr("stroke", color)
        .attr("stroke-width", 1.5)
        .attr("stroke-opacity", 0.75);
      [x1, x2].forEach((xv) => {
        whiskerG
          .append("line")
          .attr("x1", xv)
          .attr("x2", xv)
          .attr("y1", yPos - 4)
          .attr("y2", yPos + 4)
          .attr("stroke", color)
          .attr("stroke-width", 1.3);
      });

      const yPct = Math.round(p.yRate * 100);
      const owPct = Math.round(p.row.one_word_rate * 100);
      showTooltip(
        evt,
        [
          p.row.display_name,
          p.row.model,
          `${xMeta.label}: med ${formatXValue(xField, p.xMed)} (${formatXValue(
            xField,
            p.xMin
          )}–${formatXValue(xField, p.xMax)})`,
          `${yMeta.label}: ${p.yCount}/${p.row.trial_count} (${yPct}%)`,
          `1-word: ${p.row.one_word_count}/${p.row.trial_count} (${owPct}%)`,
        ].join("\n")
      );
    })
    .on("mouseleave", () => {
      highlightLab(state.analysis.pinnedLab);
      whiskerG.selectAll("*").remove();
      hideTooltip();
    })
    .on("click", (_, p) => selectPoint(p));

  hitDots.on("click", (_, p) => selectPoint(p));

  function syncLegendUI() {
    metaBar.querySelectorAll(".lab-legend-item").forEach((btn) => {
      const isPinned = state.analysis.pinnedLab === btn.dataset.lab;
      const isDimmed = Boolean(state.analysis.pinnedLab && !isPinned);
      btn.classList.toggle("is-active", isPinned);
      btn.classList.toggle("is-dimmed", isDimmed);
      btn.setAttribute("aria-pressed", String(isPinned));
    });
  }

  // Clear stale pinnedLab if that lab is no longer in the filtered view
  if (state.analysis.pinnedLab && !labColors.has(state.analysis.pinnedLab)) {
    state.analysis.pinnedLab = null;
  }
  syncLegendUI();
  highlightLab(state.analysis.pinnedLab);

  // Lab legend hover & click-to-pin highlight
  metaBar.querySelectorAll(".lab-legend-item").forEach((btn) => {
    btn.addEventListener("mouseenter", () => highlightLab(btn.dataset.lab));
    btn.addEventListener("mouseleave", () => highlightLab(state.analysis.pinnedLab));
    btn.addEventListener("click", () => {
      const lab = btn.dataset.lab;
      state.analysis.pinnedLab = state.analysis.pinnedLab === lab ? null : lab;
      syncLegendUI();
      highlightLab(state.analysis.pinnedLab);
    });
  });

  // Restore selected sidenote if still in filtered view
  if (state.analysis.selectedConditionId) {
    const matched = points.find((p) => p.row.condition_id === state.analysis.selectedConditionId);
    if (matched) {
      showAnalysisSidenote(matched, xField, yMeta, onViewInExplore, {
        onClearSelection: syncDotSelectionUI,
      });
    } else if (isMobileSheetViewport() && isMobileSheetOpen()) {
      closeMobileSheet({ clearSelection: false });
    }
  } else if (isMobileSheetViewport() && isMobileSheetOpen()) {
    closeMobileSheet({ clearSelection: false });
  }
}
