import { renderAnalysis, syncAnalysisControls } from "./analysis.js";
import {
  renderCompanionTable,
  renderConditionSidenote,
  renderExploreIntro,
  renderMatrix,
  renderPromptSwitcher,
  updatePromptSwitcherUI,
} from "./explore.js";
import { renderParallelView } from "./parallel.js";
import {
  REASONING_ORDER,
  buildHarnessChips,
  buildRangesPanel,
  buildReasoningChips,
  buildReasoningPresets,
  closeMobileSheet,
  computeFilteredView,
  escapeHtml,
  formatCost,
  formatTok,
  formatTokCompact,
  formatUserPrompt,
  getActivePromptGroup,
  getActivePromptSnapshot,
  getHarnessFilteredSnapshot,
  hideTooltip,
  isDarkMode,
  isMobileSheetOpen,
  isMobileSheetViewport,
  openMobileSheet,
  positionModelPopover,
  prepareSnapshot,
  renderModelPopover,
  resetFilters,
  setAllTrialsView,
  setModelPopoverOpen,
  setSelectedModels,
  showTooltip,
  state,
  updateFiltersToggleBadge,
  updateModelTriggerSummary,
  updateRangesSummaryBadges,
} from "./shared.js";

function parseRoute() {
  const h = window.location.hash;
  if (h === "#about") return "about";
  if (h === "#analysis") return "analysis";
  if (h === "#parallel") return "parallel";
  return "explore";
}

function syncSecondaryControlsVisibility() {
  const isExplore = state.route === "explore";
  const toggleBtn = document.getElementById("filters-toggle-btn");
  const secondaryRow = document.getElementById("secondary-controls-row");
  const rangesPanel = document.getElementById("ranges-panel");

  if (toggleBtn) {
    toggleBtn.hidden = !isExplore;
    toggleBtn.setAttribute("aria-expanded", String(state.filtersOpen));
    const caret = toggleBtn.querySelector(".caret");
    if (caret) caret.textContent = state.filtersOpen ? "▴" : "▾";
  }

  const showSecondary = !isExplore || state.filtersOpen;
  if (secondaryRow) secondaryRow.hidden = !showSecondary;
  if (rangesPanel) rangesPanel.hidden = !(state.rangesOpen && showSecondary);
}

function syncRoute() {
  const route = parseRoute();
  state.route = route;

  const isExplore = route === "explore";
  const isAnalysis = route === "analysis";
  const isParallel = route === "parallel";
  const isAbout = route === "about";

  const activeGroup = getActivePromptGroup(state.snapshot);
  const activePrompt = activeGroup ? activeGroup.user_prompt : state.snapshot?.meta?.user_prompt;
  const isMultiTurn = Array.isArray(activePrompt);
  document.getElementById("explore-intro").hidden = !isExplore || isMultiTurn;
  document.getElementById("filter-toolbar").hidden = isAbout;
  document.getElementById("explore-controls").hidden = !isExplore;
  document.getElementById("analysis-controls").hidden = !isAnalysis;
  syncSecondaryControlsVisibility();

  document.getElementById("view-explore").hidden = !isExplore;
  document.getElementById("view-analysis").hidden = !isAnalysis;
  document.getElementById("view-parallel").hidden = !isParallel;
  document.getElementById("view-about").hidden = !isAbout;

  document.getElementById("nav-explore").classList.toggle("is-active", isExplore);
  document.getElementById("nav-analysis").classList.toggle("is-active", isAnalysis);
  document.getElementById("nav-parallel").classList.toggle("is-active", isParallel);
  document.getElementById("nav-about").classList.toggle("is-active", isAbout);

  hideTooltip();
  closeMobileSheet({ clearSelection: false });
  if (state.snapshot && !isAbout) {
    renderAll();
  }
}

function renderAboutProvenance(snapshot) {
  const { meta } = snapshot;
  const exportedDate = meta.exported_at
    ? meta.exported_at.slice(0, 19).replace("T", " ") + " UTC"
    : "—";
  const oneWordPct =
    meta.trial_count > 0 ? Math.round((meta.single_word_count / meta.trial_count) * 100) : 0;
  const promptsSummary =
    Array.isArray(meta.prompts) && meta.prompts.length > 1
      ? `${meta.prompts.length} prompts (${meta.prompts
          .map((p) => `${p.study}: ${p.label}`)
          .join(", ")})`
      : formatUserPrompt(
          meta.user_prompt ?? (Array.isArray(meta.prompts) && meta.prompts[0]?.user_prompt)
        );
  const items = [
    ["Exported", exportedDate],
    ["Batches", (meta.batch_names || []).join(", ") || (meta.batch_ids || []).join(", ") || "—"],
    ["Batch IDs", (meta.batch_ids || []).join(", ") || "—"],
    ["Stages", (meta.stages || []).join(", ") || (meta.stage != null ? String(meta.stage) : "—")],
    ["Prompt", promptsSummary],
    ["Normalization", meta.normalization_version || "v1"],
    ["Trials / Conditions", `${meta.trial_count} / ${meta.condition_count}`],
    ["1-Word Compliance", `${meta.single_word_count}/${meta.trial_count} (${oneWordPct}%)`],
    ["Exceptions", String(meta.exception_count)],
    ["Unique Words", String(meta.unique_word_count)],
    ["Top Word", meta.top_word || "—"],
  ];
  document.getElementById("about-provenance").innerHTML = items
    .map(
      ([k, v]) => `
      <div class="prov-item">
        <span class="prov-label">${escapeHtml(k)}</span>
        <span class="prov-value">${escapeHtml(v)}</span>
      </div>
    `
    )
    .join("");
}

function viewInExplore(model) {
  setSelectedModels(new Set([model]), renderAll);
  window.location.hash = "#explore";
}

function viewConditionInExplore(row) {
  state.selectedSidenote = { type: "row", conditionId: row.condition_id };
  viewInExplore(row.model);
}

function renderAll() {
  if (!state.snapshot) return;
  const view = computeFilteredView();
  const meta = state.snapshot.meta;
  const activeGroup = getActivePromptGroup(state.snapshot);
  const scopeTrials = activeGroup ? activeGroup.trial_count : meta.trial_count;
  const scopeConds = activeGroup ? activeGroup.condition_count : meta.condition_count;
  document.getElementById("match-counter").textContent =
    `Showing ${view.totals.trial_count}/${scopeTrials} trials · ${view.totals.condition_count}/${scopeConds} conditions`;

  if (state.route === "analysis") {
    renderAnalysis(view, { onReset: renderAll, onViewInExplore: viewInExplore });
  } else if (state.route === "parallel") {
    renderParallelView(document.getElementById("parallel-root"), {
      view,
      snapshot: getActivePromptSnapshot(state.snapshot),
      isDark: isDarkMode(),
      reasoningOrder: REASONING_ORDER,
      showTooltip,
      hideTooltip,
      formatCost,
      formatTok,
      formatTokCompact,
      escapeHtml,
      resetFilters: () => resetFilters(renderAll),
      renderConditionSidenote,
      isMobileSheetViewport,
      isMobileSheetOpen,
      openMobileSheet,
      closeMobileSheet,
      onViewInExplore: viewConditionInExplore,
    });
  } else if (state.route === "explore") {
    updatePromptSwitcherUI();
    renderExploreIntro(state.snapshot, () => setAllTrialsView(renderAll));
    renderMatrix(view, renderAll);
    renderCompanionTable(view);
  }
}

function wireControls() {
  const modelBtn = document.getElementById("filter-model-btn");
  const modelAnchor = document.getElementById("model-filter-group");
  const modelSearchInput = document.getElementById("model-search-input");

  modelBtn.addEventListener("click", () => {
    setModelPopoverOpen(!state.modelPopoverOpen, false, renderAll);
  });

  modelSearchInput.addEventListener("input", (evt) => {
    state.modelSearch = evt.target.value;
    renderModelPopover(renderAll);
  });

  document.addEventListener("click", (evt) => {
    if (state.modelPopoverOpen && modelAnchor && !modelAnchor.contains(evt.target)) {
      setModelPopoverOpen(false, false, renderAll);
    }
  });

  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && state.modelPopoverOpen) {
      setModelPopoverOpen(false, true, renderAll);
    }
  });

  const infoBtn = document.getElementById("reasoning-info-btn");
  const reasoningTip =
    "Requested reasoning level sent to the OpenRouter API; actual reasoning behavior and token budget vary across models and providers.";
  infoBtn.addEventListener("mouseenter", (evt) => showTooltip(evt, reasoningTip));
  infoBtn.addEventListener("focus", (evt) => showTooltip(evt, reasoningTip));
  infoBtn.addEventListener("mouseleave", hideTooltip);
  infoBtn.addEventListener("blur", hideTooltip);

  const rangesToggleBtn = document.getElementById("ranges-toggle-btn");
  rangesToggleBtn.addEventListener("click", () => {
    state.rangesOpen = !state.rangesOpen;
    rangesToggleBtn.setAttribute("aria-expanded", String(state.rangesOpen));
    syncSecondaryControlsVisibility();
    if (state.rangesOpen && state.snapshot) {
      buildRangesPanel(getActivePromptSnapshot(state.snapshot), renderAll);
    }
    const caret = rangesToggleBtn.querySelector(".caret");
    if (caret) caret.textContent = state.rangesOpen ? "▴" : "▾";
    updateRangesSummaryBadges(renderAll);
  });

  const filtersToggleBtn = document.getElementById("filters-toggle-btn");
  if (filtersToggleBtn) {
    filtersToggleBtn.addEventListener("click", () => {
      state.filtersOpen = !state.filtersOpen;
      syncSecondaryControlsVisibility();
    });
  }

  // Explore controls
  const scaleBtn = document.getElementById("scale-toggle-btn");
  const syncScaleBtn = () => {
    const isNum = state.metric !== "overall";
    scaleBtn.hidden = !isNum;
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
      state.metric = nextMetric;
      document.querySelectorAll("#metric-toggle .seg-btn").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.metric === nextMetric);
      });
      syncScaleBtn();
      updateFiltersToggleBadge();
      renderAll();
    });
  });

  const sortBtn = document.getElementById("sort-dir-btn");
  sortBtn.addEventListener("click", () => {
    state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
    sortBtn.textContent = state.sortDir === "desc" ? "↓" : "↑";
    updateFiltersToggleBadge();
    renderAll();
  });

  // Analysis controls
  document.getElementById("analysis-x-axis").addEventListener("change", (evt) => {
    state.analysis.xAxis = evt.target.value;
    renderAll();
  });
  document.getElementById("analysis-y-axis").addEventListener("change", (evt) => {
    state.analysis.yAxis = evt.target.value;
    renderAll();
  });
  document.getElementById("analysis-scale-btn").addEventListener("click", () => {
    state.analysis.logScale = !state.analysis.logScale;
    syncAnalysisControls();
    renderAll();
  });
  document.getElementById("analysis-traj-btn").addEventListener("click", () => {
    state.analysis.showTrajectories = !state.analysis.showTrajectories;
    syncAnalysisControls();
    renderAll();
  });
  document.getElementById("analysis-trend-btn").addEventListener("click", () => {
    state.analysis.showPooledTrend = !state.analysis.showPooledTrend;
    syncAnalysisControls();
    renderAll();
  });

  document.getElementById("reset-filters-btn").addEventListener("click", () => resetFilters(renderAll));
  window.addEventListener("hashchange", syncRoute);

  let lastWindowMobileSheet = isMobileSheetViewport();
  window.addEventListener("resize", () => {
    if (state.modelPopoverOpen) {
      positionModelPopover();
    }
    const nowMobileSheet = isMobileSheetViewport();
    if (nowMobileSheet !== lastWindowMobileSheet) {
      lastWindowMobileSheet = nowMobileSheet;
      if (!nowMobileSheet && isMobileSheetOpen()) {
        closeMobileSheet({ clearSelection: false });
      }
      if (state.snapshot && (state.route === "analysis" || state.route === "parallel")) {
        renderAll();
      }
    }
  });
}

async function init() {
  syncRoute();
  const res = await fetch("./snapshot.json");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} loading ./snapshot.json`);
  }
  const snapshot = await res.json();
  if (snapshot.schema_version !== "1" && snapshot.schema_version !== "2") {
    throw new Error(`Unsupported snapshot schema_version: ${snapshot.schema_version}`);
  }

  state.snapshot = prepareSnapshot(snapshot);
  const activeSnap = getActivePromptSnapshot(state.snapshot);
  renderAboutProvenance(state.snapshot);
  renderPromptSwitcher(state.snapshot, renderAll);
  renderExploreIntro(state.snapshot, () => setAllTrialsView(renderAll));
  updateModelTriggerSummary();
  renderModelPopover(renderAll);
  buildHarnessChips(activeSnap, renderAll);
  buildReasoningPresets(getHarnessFilteredSnapshot(activeSnap), renderAll);
  buildReasoningChips(activeSnap, renderAll);
  buildRangesPanel(activeSnap, renderAll);
  updateFiltersToggleBadge();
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
    root.innerHTML = `<div class="empty-state"><p>Failed to load snapshot: ${escapeHtml(
      String(err)
    )}</p></div>`;
  }
});
