/* global d3 */

import {
  BAR_BASE_Y,
  BAR_MAX_H,
  CELL_W,
  HEADER_H,
  ROW_DIVIDER_EVERY,
  WHISKER_W,
  closeMobileSheet,
  computeMatrixLayout,
  computeSnapshotSummary,
  contrastInk,
  escapeHtml,
  formatConditionSummary,
  formatCost,
  formatMetricCompact,
  formatRowLineage,
  formatStatsTooltip,
  formatTok,
  formatUserPrompt,
  getActivePromptGroup,
  getActivePromptRows,
  getActivePromptSnapshot,
  hideTooltip,
  isDarkMode,
  isMobileSheetOpen,
  isMobileSheetViewport,
  makeColorScales,
  openMobileSheet,
  renderTrialsListHtml,
  resetFilters,
  setSelectedModels,
  setSelectedPromptKey,
  showTooltip,
  state,
  truncateLabel,
} from "./shared.js";

export { computeMatrixLayout };

let introHighlightTimer = null;
let matrixResizeObserver = null;
let matrixResizeDebounceTimer = null;
let lastRenderedView = null;
let lastRenderedOnReset = null;
let lastRenderedViewportMobile = null;
let activeUpdateScrollFade = null;

function prefersReducedMotion() {
  return Boolean(
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function formatAssistantSubtitle(rows, totals) {
  if (!totals || totals.trial_count === 0) {
    return "0 responses";
  }
  const distinctModels = new Set((rows || []).map((r) => r.model)).size;
  const onePerModel = rows.length > 0 && distinctModels === rows.length;
  const firstCount = rows.length > 0 ? rows[0].trial_count : 0;
  const sameCount = onePerModel && rows.every((r) => r.trial_count === firstCount);

  if (sameCount) {
    return `${rows.length} ${rows.length === 1 ? "model" : "models"} · ${firstCount} ${firstCount === 1 ? "try" : "tries"} each`;
  }
  if (onePerModel) {
    return `${totals.trial_count} ${totals.trial_count === 1 ? "response" : "responses"} · ${rows.length} ${rows.length === 1 ? "model" : "models"}`;
  }
  return `${totals.trial_count} ${totals.trial_count === 1 ? "response" : "responses"} · ${totals.condition_count} ${totals.condition_count === 1 ? "condition" : "conditions"}`;
}

export function extractReasoningExcerpt(text, topWord, maxChars = 190) {
  const norm = String(text || "").trim().replace(/\s+/g, " ");
  if (norm.length <= maxChars) return norm;

  const lower = norm.toLowerCase();
  let anchor = -1;
  if (topWord) {
    anchor = lower.indexOf(String(topWord).toLowerCase());
  }
  if (anchor < 0) {
    anchor = lower.indexOf("random word");
  }
  if (anchor < 0) {
    anchor = lower.indexOf("one word");
  }
  if (anchor < 0) anchor = 0;

  let start = 0;
  if (anchor > maxChars * 0.55) {
    const searchFrom = Math.max(0, anchor - Math.floor(maxChars * 0.5));
    const before = norm.slice(searchFrom, anchor);
    const sentBreak = Math.max(before.lastIndexOf(". "), before.lastIndexOf("! "), before.lastIndexOf("? "));
    if (sentBreak >= 0) {
      start = searchFrom + sentBreak + 2;
    } else {
      start = searchFrom;
      const spaceIdx = norm.indexOf(" ", start);
      if (spaceIdx > 0 && spaceIdx < anchor) {
        start = spaceIdx + 1;
      }
    }
  }

  let end = Math.min(norm.length, start + maxChars);
  if (end < norm.length) {
    const lastSpace = norm.lastIndexOf(" ", end);
    if (lastSpace > start + Math.floor(maxChars * 0.6)) {
      end = lastSpace;
    }
  }

  const slice = norm.slice(start, end).trim();
  const prefix = start > 0 ? "…" : "";
  const suffix = end < norm.length ? "…" : "";
  return `${prefix}${slice}${suffix}`;
}

export function selectReasoningExcerpts(snapshot, topWord, maxCount = 3) {
  if (!snapshot || !topWord) return [];
  const lowerTop = String(topWord).toLowerCase();
  const bestByLineage = new Map();

  for (const row of snapshot.rows || []) {
    const trials = row._allTrials || Object.values(row.cells || {}).flatMap((c) => c.trials || []);
    const lineage = row._lineageDisplay || formatRowLineage(row);
    const isDefault = (row._reasoning || "default") === "default";

    for (const trial of trials) {
      if (trial.word !== topWord) continue;
      const raw = String(trial.reasoning_text || "").trim();
      if (!raw) continue;

      const norm = raw.replace(/\s+/g, " ");
      const mentionsTopWord = norm.toLowerCase().includes(lowerTop);
      const len = norm.length;
      const lenPenalty = len < 40 ? 400 + (40 - len) : len;

      const candidate = {
        row,
        trial,
        lineage,
        colKey: `word:${topWord}`,
        excerpt: extractReasoningExcerpt(raw, topWord),
        mentionsTopWord,
        lenPenalty,
        isDefault,
      };

      const prev = bestByLineage.get(lineage);
      if (!prev || compareExcerptCandidates(candidate, prev) < 0) {
        bestByLineage.set(lineage, candidate);
      }
    }
  }

  return Array.from(bestByLineage.values())
    .sort((a, b) => compareExcerptCandidates(a, b) || a.lineage.localeCompare(b.lineage))
    .slice(0, maxCount);
}

function compareExcerptCandidates(a, b) {
  if (a.mentionsTopWord !== b.mentionsTopWord) return a.mentionsTopWord ? -1 : 1;
  if (a.lenPenalty !== b.lenPenalty) return a.lenPenalty - b.lenPenalty;
  if (a.isDefault !== b.isDefault) return a.isDefault ? -1 : 1;
  const nameCmp = (a.row.display_name || "").localeCompare(b.row.display_name || "");
  if (nameCmp !== 0) return nameCmp;
  return (a.trial.slot_index ?? 0) - (b.trial.slot_index ?? 0);
}

function clearIntroHighlights() {
  if (introHighlightTimer) {
    clearTimeout(introHighlightTimer);
    introHighlightTimer = null;
  }
  if (typeof document === "undefined") return;
  document.querySelectorAll(".is-intro-highlight").forEach((el) => {
    el.classList.remove("is-intro-highlight");
  });
}

function flashIntroHighlight(kind) {
  if (typeof document === "undefined") return;
  clearIntroHighlights();

  const reduced = prefersReducedMotion();
  const scrollBehavior = reduced ? "auto" : "smooth";

  if (kind === "prompt") {
    const band = document.querySelector(".chat-prompt-band");
    const bubble = document.querySelector(".chat-bubble");
    if (band) band.scrollIntoView({ behavior: scrollBehavior, block: "nearest" });
    if (bubble) bubble.classList.add("is-intro-highlight");
  } else if (kind === "top-word") {
    const hdrScroll = document.querySelector(".matrix-words-header-scroll");
    const bodyScroll = document.querySelector(".matrix-words-body-scroll");
    const topColEl = document.querySelector(".col-metric.is-top-word-col");
    const activeCellW = document.getElementById("matrix-root")?._matrixLayout?.cellW || CELL_W;
    if (hdrScroll && topColEl) {
      const idx = Number(topColEl.dataset.colIdx || 0);
      const targetLeft = Math.max(0, idx * activeCellW - 24);
      hdrScroll.scrollLeft = targetLeft;
      if (bodyScroll) bodyScroll.scrollLeft = targetLeft;
    }
    document
      .querySelectorAll(".col-metric.is-top-word-col, .col-hdr.is-top-word-col, .intro-col-highlight")
      .forEach((el) => el.classList.add("is-intro-highlight"));
  } else if (kind === "matched-models") {
    document
      .querySelectorAll('.row-label-group[data-has-top-word="true"]')
      .forEach((el) => el.classList.add("is-intro-highlight"));
  } else if (kind === "total-models") {
    document
      .querySelectorAll(".row-label-group")
      .forEach((el) => el.classList.add("is-intro-highlight"));
  } else if (kind === "matched-labs") {
    document
      .querySelectorAll('.row-lineage-label[data-matched-lab="true"]')
      .forEach((el) => el.classList.add("is-intro-highlight"));
  }

  introHighlightTimer = setTimeout(() => {
    clearIntroHighlights();
  }, 1800);
}

export function groupSnapshotPrompts(prompts) {
  if (!Array.isArray(prompts) || prompts.length === 0) return [];
  const groups = [];
  const byStudy = new Map();
  for (const item of prompts) {
    const study = item.study || "Other";
    let group = byStudy.get(study);
    if (!group) {
      group = { study, items: [] };
      byStudy.set(study, group);
      groups.push(group);
    }
    group.items.push(item);
  }
  return groups;
}

export function updatePromptSwitcherUI() {
  if (typeof document === "undefined") return;
  document.querySelectorAll("#prompt-switcher .prompt-pill").forEach((btn) => {
    const active = btn.dataset.promptKey === state.selectedPromptKey;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
}

export function renderPromptSwitcher(snapshot, onSelectPrompt) {
  if (typeof document === "undefined") return;
  const host = document.getElementById("prompt-switcher");
  if (!host) return;

  const prompts = snapshot?.meta?.prompts;
  if (!Array.isArray(prompts) || prompts.length <= 1) {
    host.hidden = true;
    host.innerHTML = "";
    return;
  }

  host.hidden = false;
  host.innerHTML = "";
  const groups = groupSnapshotPrompts(prompts);

  groups.forEach((group, gIdx) => {
    if (gIdx > 0) {
      const sep = document.createElement("span");
      sep.className = "prompt-study-sep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "·";
      host.appendChild(sep);
    }

    const wrap = document.createElement("div");
    wrap.className = "prompt-study-group";

    const label = document.createElement("span");
    label.className = "prompt-study-label";
    label.textContent = `${group.study}:`;
    wrap.appendChild(label);

    const pillGroup = document.createElement("div");
    pillGroup.className = "segmented preset-segmented prompt-pill-group";
    pillGroup.setAttribute("role", "group");
    pillGroup.setAttribute("aria-label", `${group.study} prompts`);

    for (const p of group.items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn preset-pill prompt-pill";
      btn.dataset.promptKey = p.prompt_key;
      const isActive = p.prompt_key === state.selectedPromptKey;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
      btn.textContent = p.label;

      const tip = `${p.study}: ${p.label} (${p.trial_count} trials · ${p.condition_count} conditions)\n“${formatUserPrompt(p.user_prompt)}”`;
      btn.addEventListener("mouseenter", (evt) => showTooltip(evt, tip));
      btn.addEventListener("focus", (evt) => showTooltip(evt, tip));
      btn.addEventListener("mouseleave", hideTooltip);
      btn.addEventListener("blur", hideTooltip);
      btn.addEventListener("click", () => {
        hideTooltip();
        setSelectedPromptKey(p.prompt_key, onSelectPrompt);
        updatePromptSwitcherUI();
      });

      pillGroup.appendChild(btn);
    }

    wrap.appendChild(pillGroup);
    host.appendChild(wrap);
  });
}

export function renderExploreIntro(snapshot, onSwitchAllTrials) {
  if (typeof document === "undefined") return;
  const host = document.getElementById("explore-intro");
  if (!host) return;

  const activeSnap = getActivePromptSnapshot(snapshot);
  if (Array.isArray(activeSnap?.meta?.user_prompt)) {
    host.hidden = true;
    host.innerHTML = "";
    return;
  }

  const summary =
    snapshot === state.snapshot && state.snapshotSummary
      ? state.snapshotSummary
      : computeSnapshotSummary(activeSnap);
  if (!summary.topWord || summary.totalTrials === 0) {
    host.hidden = true;
    host.innerHTML = "";
    return;
  }
  host.hidden = false;

  host.innerHTML = `
    <p class="explore-intro-text">
      I often prompt AI to
      <button type="button" class="intro-link" data-intro-link="prompt">"${escapeHtml(summary.prompt)}"</button>
      as a quick test. What comes back?
      <button type="button" class="intro-link intro-link-accent" data-intro-link="top-word">"${escapeHtml(summary.topWordDisplay)}"</button>—<button type="button" class="intro-link intro-link-accent" data-intro-link="pct">${summary.topWordPct}%</button>
      of the time, across
      <button type="button" class="intro-link" data-intro-link="matched-models">${summary.matchedModels}</button>
      of
      <button type="button" class="intro-link" data-intro-link="total-models">${summary.totalModels}</button>
      models from
      <button type="button" class="intro-link" data-intro-link="matched-labs">${summary.matchedLabCount}</button>
      different labs.<br />
      Would two humans give you the same word?
    </p>
  `;

  const defaultSuffix = summary.hasDefault
    ? ` · ${summary.defaultTopWordPct}% (${summary.defaultTopWordTrials}/${summary.defaultTrials}) at default settings`
    : "";
  const unmatchedSuffix =
    summary.unmatchedShortModels.length > 0
      ? `; not observed in: ${summary.unmatchedShortModels.join(", ")}`
      : "";

  const tips = {
    prompt: `Prompt used across ${summary.totalTrials} trials`,
    "top-word": `${summary.topWordTrials} of ${summary.totalTrials} trials (${summary.topWordPctExact}%) across all conditions${defaultSuffix}`,
    pct: `${summary.topWordTrials} of ${summary.totalTrials} trials (${summary.topWordPctExact}%) across all conditions${defaultSuffix}`,
    "matched-models": `${summary.matchedModels} of ${summary.totalModels} models produced "${summary.topWord}" at least once${unmatchedSuffix}`,
    "total-models": `${summary.matchedModels} of ${summary.totalModels} models produced "${summary.topWord}" at least once${unmatchedSuffix}`,
    "matched-labs": `${summary.matchedLabCount} ${summary.matchedLabCount === 1 ? "lab" : "labs"}: ${summary.matchedLabs.join(", ")}`,
  };

  host.querySelectorAll("[data-intro-link]").forEach((btn) => {
    const key = btn.dataset.introLink;
    const tip = tips[key];
    if (tip) {
      btn.addEventListener("mouseenter", (evt) => showTooltip(evt, tip));
      btn.addEventListener("focus", (evt) => showTooltip(evt, tip));
      btn.addEventListener("mouseleave", hideTooltip);
      btn.addEventListener("blur", hideTooltip);
    }
    btn.addEventListener("click", () => {
      hideTooltip();
      if (key === "prompt") {
        flashIntroHighlight("prompt");
        return;
      }
      if (typeof onSwitchAllTrials === "function") {
        onSwitchAllTrials();
      }
      const highlightMap = {
        "top-word": "top-word",
        pct: "top-word",
        "matched-models": "matched-models",
        "total-models": "total-models",
        "matched-labs": "matched-labs",
      };
      flashIntroHighlight(highlightMap[key] || "top-word");
    });
  });
}

function renderDefaultSidenote(panel, snapshot, onUpdate) {
  if (!panel) return;
  const summary = state.snapshotSummary || computeSnapshotSummary(snapshot);
  const topWord = summary.topWord;
  const excerpts = selectReasoningExcerpts(snapshot, topWord, 3);

  if (excerpts.length === 0) {
    panel.innerHTML = `
      <h3>Cell detail</h3>
      <p>Click any cell in the matrix to inspect its raw responses and reasoning trace, or click a row label for its Condition spec.</p>
    `;
    return;
  }

  panel.innerHTML = `
    <h3>Thinking out loud</h3>
    <p class="sidenote-meta">Models choosing “${escapeHtml(topWord)}”</p>
    <div class="sidenote-excerpts">
      ${excerpts
      .map(
        (item, idx) => `
        <button type="button" class="excerpt-card" data-excerpt-idx="${idx}">
          <div class="excerpt-header">
            <span class="excerpt-model">${escapeHtml(item.row.display_name)}</span>
            <span class="excerpt-lineage">${escapeHtml(item.lineage)}</span>
          </div>
          <blockquote class="excerpt-quote">“${escapeHtml(item.excerpt)}”</blockquote>
        </button>
      `
      )
      .join("")}
    </div>
    <p class="sidenote-footer-hint">Click any cell in the matrix to inspect its raw responses and reasoning trace, or click a row label for its Condition spec.</p>
  `;

  panel.querySelectorAll(".excerpt-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.excerptIdx);
      const item = excerpts[idx];
      if (!item) return;
      const cell = item.row.cells && item.row.cells[item.colKey];
      if (!cell) return;
      showCellSidenote(
        item.row,
        { key: item.colKey, label: topWord },
        cell,
        onUpdate,
        { fromExcerpt: true }
      );
    });
  });
}

function renderCellSidenoteContent(
  panel,
  row,
  col,
  cell,
  onUpdate = null,
  { showBackToHighlights = true, onBackToHighlights = null } = {}
) {
  if (!panel) return;
  const sharePct = Math.round(cell.share * 100);
  const condJson = JSON.stringify(row.condition || {}, null, 2);
  const harnessName = row._harness || row.harness || row.condition?.harness?.name || null;
  const harnessVersion = row._harnessVersion || row.harness_version || row.condition?.harness?.version || null;
  const harnessMeta = harnessName
    ? ` · ${escapeHtml(harnessName)}${harnessVersion ? `@${escapeHtml(harnessVersion)}` : ""}`
    : "";

  panel.innerHTML = `
    ${showBackToHighlights ? `<button type="button" class="sidenote-back-btn" id="sidenote-back-highlights">← Back to highlights</button>` : ""}
    <h3>${escapeHtml(row.display_name)} → ${escapeHtml(col.label)}</h3>
    <p class="sidenote-meta">${escapeHtml(row._lineageDisplay || formatRowLineage(row))}${harnessMeta} · ${cell.count} of ${row.trial_count} slots (${sharePct}%)</p>
    <details class="condition-details">
      <summary>Condition spec (<code>${escapeHtml(row.model)}</code>)</summary>
      <pre class="condition-spec">${escapeHtml(condJson)}</pre>
    </details>
    <div style="margin-top:0.75rem;">
      ${renderTrialsListHtml(cell.trials)}
    </div>
  `;

  if (showBackToHighlights && typeof onBackToHighlights === "function") {
    const backBtn = panel.querySelector("#sidenote-back-highlights");
    if (backBtn) {
      backBtn.addEventListener("click", onBackToHighlights);
    }
  }
}

function showCellSidenote(row, col, cell, onUpdate = null, options = {}) {
  state.selectedSidenote = {
    type: "cell",
    conditionId: row.condition_id,
    colKey: col.key,
    fromExcerpt: Boolean(options.fromExcerpt),
  };
  if (isMobileSheetViewport()) {
    openMobileSheet(
      (bodyEl) =>
        renderCellSidenoteContent(bodyEl, row, col, cell, onUpdate, {
          showBackToHighlights: false,
        }),
      {
        onDismiss: () => {
          state.selectedSidenote = null;
        },
      }
    );
    return;
  }
  const panel = document.getElementById("cell-sidenote");
  renderCellSidenoteContent(panel, row, col, cell, onUpdate, {
    showBackToHighlights: true,
    onBackToHighlights: () => {
      state.selectedSidenote = null;
      renderDefaultSidenote(panel, getActivePromptSnapshot(state.snapshot), onUpdate);
    },
  });
}

export function renderConditionSidenote(panel, row, options = {}) {
  if (!panel || !row) return;
  const pct = Math.round(row.one_word_rate * 100);
  const condJson = JSON.stringify(row.condition || {}, null, 2);
  const harnessName = row._harness || row.harness || row.condition?.harness?.name || null;
  const harnessVersion = row._harnessVersion || row.harness_version || row.condition?.harness?.version || null;
  const harnessMeta = harnessName
    ? ` · ${escapeHtml(harnessName)}${harnessVersion ? `@${escapeHtml(harnessVersion)}` : ""}`
    : "";
  const onUpdate = options.onUpdate || null;
  panel.innerHTML = `
    ${options.showBackToHighlights ? `<button type="button" class="sidenote-back-btn" id="sidenote-back-highlights">← Back to highlights</button>` : ""}
    <h3>${escapeHtml(row.display_name)}</h3>
    <p class="sidenote-meta">${escapeHtml(row._lineageDisplay || formatRowLineage(row))} · ${escapeHtml(row.model)}${harnessMeta} · 1-Word: ${row.one_word_count}/${row.trial_count} (${pct}%)</p>
    <div class="sidenote-actions">
      ${options.showViewInExplore ? `<button type="button" class="reset-btn" id="sidenote-view-explore-btn">View in Explore →</button>` : ""}
      ${!options.showViewInExplore ? `<button type="button" class="sidenote-action-btn" id="sidenote-only-model">Only this model</button><button type="button" class="sidenote-action-btn" id="sidenote-exclude-model">Exclude this model</button>` : ""}
    </div>
    <pre class="condition-spec">${escapeHtml(condJson)}</pre>
  `;
  if (options.showBackToHighlights && typeof options.onBackToHighlights === "function") {
    const backBtn = panel.querySelector("#sidenote-back-highlights");
    if (backBtn) backBtn.addEventListener("click", () => options.onBackToHighlights());
  }
  if (options.showViewInExplore && typeof options.onViewInExplore === "function") {
    const btn = panel.querySelector("#sidenote-view-explore-btn");
    if (btn) btn.addEventListener("click", () => options.onViewInExplore(row));
  }
  const onlyBtn = panel.querySelector("#sidenote-only-model");
  const exclBtn = panel.querySelector("#sidenote-exclude-model");
  if (onlyBtn) {
    onlyBtn.addEventListener("click", () => {
      if (typeof options.onFilterApplied === "function") options.onFilterApplied();
      setSelectedModels(new Set([row.model]), onUpdate);
    });
  }
  if (exclBtn) {
    exclBtn.addEventListener("click", () => {
      const next = new Set(state.selectedModels);
      next.delete(row.model);
      if (typeof options.onFilterApplied === "function") options.onFilterApplied();
      setSelectedModels(next, onUpdate);
    });
  }
}

function showConditionSidenote(row, onUpdate) {
  state.selectedSidenote = { type: "row", conditionId: row.condition_id };
  if (isMobileSheetViewport()) {
    openMobileSheet(
      (bodyEl) =>
        renderConditionSidenote(bodyEl, row, {
          onUpdate,
          showBackToHighlights: false,
          onFilterApplied: () => {
            state.selectedSidenote = null;
            closeMobileSheet({ clearSelection: false });
          },
        }),
      {
        onDismiss: () => {
          state.selectedSidenote = null;
        },
      }
    );
    return;
  }
  const panel = document.getElementById("cell-sidenote");
  renderConditionSidenote(panel, row, {
    onUpdate,
    showBackToHighlights: true,
    onBackToHighlights: () => {
      state.selectedSidenote = null;
      renderDefaultSidenote(panel, getActivePromptSnapshot(state.snapshot), onUpdate);
    },
  });
}

export function renderChatPromptBoxHtml(userPrompt, assistantSubtitle) {
  const isMultiTurn = Array.isArray(userPrompt) && userPrompt.length > 1;
  if (!isMultiTurn) {
    const promptText = Array.isArray(userPrompt)
      ? userPrompt[0] || "Give me one word."
      : userPrompt || "Give me one word.";
    return `
      <div class="chat-prompt-box">
        <div class="chat-user-row">
          <span class="chat-bubble">“${escapeHtml(promptText)}”</span>
        </div>
        <div class="chat-assistant-line">
          <strong>Assistant</strong> (${escapeHtml(assistantSubtitle)}):
        </div>
      </div>
    `;
  }

  const priorTurnsHtml = userPrompt
    .slice(0, -1)
    .map(
      (prompt) => `
        <div class="chat-user-row chat-user-row-prior">
          <span class="chat-bubble chat-bubble-prior">“${escapeHtml(prompt)}”</span>
        </div>
        <div class="chat-assistant-line chat-assistant-prior">
          <strong>Assistant:</strong> <span class="chat-assistant-ellipsis">…</span>
        </div>
      `
    )
    .join("");
  const finalPrompt = userPrompt[userPrompt.length - 1];
  return `
    <div class="chat-prompt-box">
      ${priorTurnsHtml}
      <div class="chat-user-row">
        <span class="chat-bubble">“${escapeHtml(finalPrompt)}”</span>
      </div>
      <div class="chat-assistant-line">
        <strong>Assistant</strong> (${escapeHtml(assistantSubtitle)}):
      </div>
    </div>
  `;
}

function ensureMatrixResizeObserver(root) {
  if (typeof ResizeObserver === "undefined" || !root) return;
  if (matrixResizeObserver) {
    matrixResizeObserver.disconnect();
  }
  matrixResizeObserver = new ResizeObserver(() => {
    if (typeof activeUpdateScrollFade === "function") {
      activeUpdateScrollFade();
    }
    if (matrixResizeDebounceTimer) clearTimeout(matrixResizeDebounceTimer);
    matrixResizeDebounceTimer = setTimeout(() => {
      matrixResizeDebounceTimer = null;
      if (state.route !== "explore" || !lastRenderedView) return;
      const outer = root.querySelector(".matrix-outer-wrap");
      const width =
        outer?.getBoundingClientRect?.().width ||
        root.getBoundingClientRect?.().width ||
        0;
      if (width <= 0) return;
      const vw = typeof window !== "undefined" ? window.innerWidth : width;
      const { columns } = lastRenderedView;
      const leftCols = columns.filter((c) => c.kind !== "exception");
      const excCols = columns.filter((c) => c.kind === "exception");
      const nextLayout = computeMatrixLayout(
        width,
        leftCols.length,
        excCols.length,
        state.metric !== "overall",
        vw
      );
      const nextKey = [
        nextLayout.compact,
        nextLayout.pinRight,
        nextLayout.marginLeft,
        nextLayout.cellW,
        nextLayout.cellH,
      ].join("|");
      const nowMobileSheet = isMobileSheetViewport();
      if (nextKey !== root._matrixLayoutKey || nowMobileSheet !== lastRenderedViewportMobile) {
        if (!nowMobileSheet && isMobileSheetOpen()) {
          closeMobileSheet({ clearSelection: false });
        }
        renderMatrix(lastRenderedView, lastRenderedOnReset);
      } else if (typeof activeUpdateScrollFade === "function") {
        activeUpdateScrollFade();
      }
    }, 80);
  });
  matrixResizeObserver.observe(root);
}

export function renderMatrix(view, onReset) {
  const root = document.getElementById("matrix-root");
  lastRenderedView = view;
  lastRenderedOnReset = onReset;
  lastRenderedViewportMobile = isMobileSheetViewport();

  const prevHdrScroll = root.querySelector(".matrix-words-header-scroll")?.scrollLeft || 0;
  const prevBodyScroll = root.querySelector(".matrix-words-body-scroll")?.scrollLeft || 0;
  const prevScrollLeft = Math.max(prevHdrScroll, prevBodyScroll);
  root.innerHTML = "";
  activeUpdateScrollFade = null;

  const activeGroup = getActivePromptGroup(state.snapshot);
  const activeSnap = getActivePromptSnapshot(state.snapshot);
  const { columns, rows, totals } = view;
  const chatBand = document.createElement("div");
  chatBand.className = "chat-prompt-band";
  chatBand.innerHTML = renderChatPromptBoxHtml(
    activeGroup ? activeGroup.user_prompt : state.snapshot.meta.user_prompt,
    formatAssistantSubtitle(rows, totals)
  );
  root.appendChild(chatBand);

  if (totals.trial_count === 0) {
    if (isMobileSheetOpen()) closeMobileSheet({ clearSelection: false });
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <p>No matching Trials for the current filter selection.</p>
      <button type="button" class="reset-btn" id="empty-reset-btn">Reset filters</button>
    `;
    root.appendChild(empty);
    document.getElementById("empty-reset-btn").addEventListener("click", () => resetFilters(onReset));
    ensureMatrixResizeObserver(root);
    return;
  }

  const splitLayout = document.createElement("div");
  splitLayout.className = "split-layout";
  splitLayout.innerHTML = `
    <div class="matrix-outer-wrap">
      <div class="matrix-sticky-header" id="matrix-sticky-header"></div>
      <div id="matrix-body-host"></div>
    </div>
    <aside class="sidenote-panel" id="cell-sidenote"></aside>
  `;
  root.appendChild(splitLayout);
  const sidenotePanel = document.getElementById("cell-sidenote");
  renderDefaultSidenote(sidenotePanel, activeSnap, onReset);

  const isTokenMetric = state.metric !== "overall";
  const leftCols = columns.filter((c) => c.kind !== "exception");
  const excCols = columns.filter((c) => c.kind === "exception");

  const outerWrap = splitLayout.querySelector(".matrix-outer-wrap");
  const measuredWidth =
    outerWrap?.getBoundingClientRect?.().width ||
    root.getBoundingClientRect?.().width ||
    (typeof window !== "undefined" ? window.innerWidth : 1050);
  const vw = typeof window !== "undefined" ? window.innerWidth : measuredWidth;
  const layout = computeMatrixLayout(
    measuredWidth,
    leftCols.length,
    excCols.length,
    isTokenMetric,
    vw
  );
  root._matrixLayout = layout;
  root._matrixLayoutKey = [
    layout.compact,
    layout.pinRight,
    layout.marginLeft,
    layout.cellW,
    layout.cellH,
  ].join("|");

  const {
    compact,
    pinRight,
    marginLeft,
    cellW,
    cellH,
    colHeaderFontSize,
    wordsW: wordsFullW,
    excW,
    rightW,
  } = layout;
  const scrollSvgW = pinRight ? wordsFullW : wordsFullW + rightW;
  const gridH = rows.length * cellH;
  const bodyH = gridH + 28;
  const scales = makeColorScales(isDarkMode());

  const maxColCount = d3.max(columns, (c) => c.count) || 1;
  const colStatsList = columns.map((c) => c.stats).filter(Boolean);
  const colYMin = colStatsList.length ? d3.min(colStatsList, (s) => s.min) : 0;
  const colYMaxRaw = colStatsList.length ? d3.max(colStatsList, (s) => s.max) : 1;
  const colPosVals = colStatsList
    .flatMap((s) => [s.min, s.q1, s.median, s.q3, s.max])
    .filter((v) => v > 0);
  const colYLogMin =
    colYMin > 0
      ? colYMin
      : colPosVals.length
        ? d3.min(colPosVals)
        : state.metric === "cost_usd"
          ? 1e-6
          : 1;
  const colYLogMax = Math.max(colYLogMin * 2, colYMaxRaw);
  const colYLinMax =
    colYMaxRaw === colYMin ? colYMin + (state.metric === "cost_usd" ? 0.0001 : 1) : colYMaxRaw;
  const colYScale = state.logScale
    ? d3.scaleLog().domain([colYLogMin, colYLogMax]).range([BAR_BASE_Y, BAR_BASE_Y - BAR_MAX_H])
    : d3.scaleLinear().domain([colYMin, colYLinMax]).range([BAR_BASE_Y, BAR_BASE_Y - BAR_MAX_H]);
  const colYPos = (v) => colYScale(state.logScale ? Math.max(colYLogMin, v) : v);

  const rowStatsList = rows.map((r) => r.token_stats).filter(Boolean);
  const rowXMin = rowStatsList.length ? d3.min(rowStatsList, (s) => s.min) : 0;
  const rowXMaxRaw = rowStatsList.length ? d3.max(rowStatsList, (s) => s.max) : 1;
  const rowPosVals = rowStatsList
    .flatMap((s) => [s.min, s.q1, s.median, s.q3, s.max])
    .filter((v) => v > 0);
  const rowXLogMin =
    rowXMin > 0
      ? rowXMin
      : rowPosVals.length
        ? d3.min(rowPosVals)
        : state.metric === "cost_usd"
          ? 1e-6
          : 1;
  const rowXLogMax = Math.max(rowXLogMin * 2, rowXMaxRaw);
  const rowXLinMax =
    rowXMaxRaw === rowXMin ? rowXMin + (state.metric === "cost_usd" ? 0.0001 : 1) : rowXMaxRaw;
  const rowWhiskerScale = state.logScale
    ? d3.scaleLog().domain([rowXLogMin, rowXLogMax]).range([0, WHISKER_W])
    : d3.scaleLinear().domain([rowXMin, rowXLinMax]).range([0, WHISKER_W]);
  const rowXPos = (v) => rowWhiskerScale(state.logScale ? Math.max(rowXLogMin, v) : v);

  // --- Sticky Header Band ---
  const hdrWrap = d3
    .select("#matrix-sticky-header")
    .append("div")
    .attr("class", `matrix-split${pinRight ? "" : " is-unpinned-right"}`);
  const hdrLeftSvg = hdrWrap
    .append("svg")
    .attr("class", "tufte-svg matrix-left-svg")
    .attr("width", marginLeft)
    .attr("height", HEADER_H)
    .attr("viewBox", `0 0 ${marginLeft} ${HEADER_H}`);
  const hdrLeftG = hdrLeftSvg.append("g").attr("transform", `translate(${marginLeft},${HEADER_H})`);

  const hdrWordsWrap = hdrWrap.append("div").attr("class", "matrix-words-wrap");
  const hdrWordsScroll = hdrWordsWrap
    .append("div")
    .attr("class", "matrix-words-scroll matrix-words-header-scroll");
  const hdrWordsSvg = hdrWordsScroll
    .append("svg")
    .attr("class", "tufte-svg")
    .attr("width", scrollSvgW)
    .attr("height", HEADER_H)
    .attr("viewBox", `0 0 ${scrollSvgW} ${HEADER_H}`);
  const hdrWordsG = hdrWordsSvg.append("g").attr("transform", `translate(0,${HEADER_H})`);

  let hdrRightG;
  if (pinRight) {
    const hdrRightSvg = hdrWrap
      .append("svg")
      .attr("class", "tufte-svg matrix-right-svg")
      .attr("width", rightW)
      .attr("height", HEADER_H)
      .attr("viewBox", `0 0 ${rightW} ${HEADER_H}`);
    hdrRightG = hdrRightSvg.append("g").attr("transform", `translate(0,${HEADER_H})`);
  } else {
    hdrRightG = hdrWordsG.append("g").attr("transform", `translate(${wordsFullW},0)`);
  }

  // --- Body Band ---
  const bodyWrap = d3
    .select("#matrix-body-host")
    .append("div")
    .attr("class", `matrix-split${pinRight ? "" : " is-unpinned-right"}`);
  const bodyLeftSvg = bodyWrap
    .append("svg")
    .attr("class", "tufte-svg matrix-left-svg")
    .attr("width", marginLeft)
    .attr("height", bodyH)
    .attr("viewBox", `0 0 ${marginLeft} ${bodyH}`);
  const bodyLeftG = bodyLeftSvg.append("g");

  const bodyWordsWrap = bodyWrap.append("div").attr("class", "matrix-words-wrap");
  const bodyWordsScroll = bodyWordsWrap
    .append("div")
    .attr("class", "matrix-words-scroll matrix-words-body-scroll");
  const bodyWordsSvg = bodyWordsScroll
    .append("svg")
    .attr("class", "tufte-svg")
    .attr("width", scrollSvgW)
    .attr("height", bodyH)
    .attr("viewBox", `0 0 ${scrollSvgW} ${bodyH}`);
  const bodyWordsG = bodyWordsSvg.append("g");

  let bodyRightG;
  if (pinRight) {
    const bodyRightSvg = bodyWrap
      .append("svg")
      .attr("class", "tufte-svg matrix-right-svg")
      .attr("width", rightW)
      .attr("height", bodyH)
      .attr("viewBox", `0 0 ${rightW} ${bodyH}`);
    bodyRightG = bodyRightSvg.append("g");
  } else {
    bodyRightG = bodyWordsG.append("g").attr("transform", `translate(${wordsFullW},0)`);
  }

  // Sync horizontal scroll between sticky header and body, and update right-edge fade cue
  const hdrScrollNode = hdrWordsScroll.node();
  const bodyScrollNode = bodyWordsScroll.node();
  const hdrWrapNode = hdrWordsWrap.node();
  const bodyWrapNode = bodyWordsWrap.node();
  const updateScrollFade = () => {
    const hasMoreRight =
      bodyScrollNode.scrollWidth - bodyScrollNode.clientWidth - bodyScrollNode.scrollLeft > 2;
    hdrWrapNode.classList.toggle("has-scroll-right", hasMoreRight);
    bodyWrapNode.classList.toggle("has-scroll-right", hasMoreRight);
  };
  activeUpdateScrollFade = updateScrollFade;

  let syncing = false;
  hdrScrollNode.addEventListener("scroll", () => {
    if (syncing) return;
    syncing = true;
    bodyScrollNode.scrollLeft = hdrScrollNode.scrollLeft;
    syncing = false;
    updateScrollFade();
  });
  bodyScrollNode.addEventListener("scroll", () => {
    if (syncing) return;
    syncing = true;
    hdrScrollNode.scrollLeft = bodyScrollNode.scrollLeft;
    syncing = false;
    updateScrollFade();
  });
  if (prevScrollLeft > 0) {
    hdrScrollNode.scrollLeft = prevScrollLeft;
    bodyScrollNode.scrollLeft = prevScrollLeft;
  }
  updateScrollFade();

  // Leader arrow from Assistant (...): down to the x-axis word labels (desktop single-line only)
  if (!compact) {
    hdrLeftG
      .append("path")
      .attr("d", `M -52 ${-HEADER_H} L -52 -25 Q -52 -15 -42 -15 L -6 -15`)
      .attr("fill", "none")
      .attr("stroke", "var(--tufte-text-secondary)")
      .attr("stroke-width", 1.2);
    hdrLeftG
      .append("polygon")
      .attr("points", "-8,-18 -2,-15 -8,-12")
      .attr("fill", "var(--tufte-text-secondary)");
  }

  // Range-frame y-axis on left header when in token view
  if (isTokenMetric && colStatsList.length > 0) {
    const axisX = -10;
    const domMin = state.logScale ? colYLogMin : colYMin;
    const domMax = state.logScale ? colYLogMax : colYLinMax;
    const yTop = colYScale(domMax);
    const yBot = colYScale(domMin);
    hdrLeftG
      .append("line")
      .attr("x1", axisX)
      .attr("x2", axisX)
      .attr("y1", yTop)
      .attr("y2", yBot)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.9);

    const logTicks =
      state.metric === "cost_usd"
        ? [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
        : [1, 10, 100, 1000, 10000, 100000];
    const candidates = state.logScale
      ? logTicks.filter((v) => v > domMin && v < domMax)
      : d3.ticks(domMin, domMax, 2).filter((v) => v > domMin && v < domMax);

    const tickEntries = [{ val: domMin, label: formatMetricCompact(colYMin, state.metric), y: yBot }];
    for (const tv of candidates) {
      const ty = colYScale(tv);
      const lastY = tickEntries[tickEntries.length - 1].y;
      if (Math.abs(ty - yTop) >= 12 && Math.abs(ty - lastY) >= 12) {
        tickEntries.push({ val: tv, label: formatMetricCompact(tv, state.metric), y: ty });
      }
    }
    tickEntries.push({ val: domMax, label: formatMetricCompact(colYMaxRaw, state.metric), y: yTop });

    tickEntries.forEach(({ label, y: ty }) => {
      hdrLeftG
        .append("line")
        .attr("x1", axisX - 4)
        .attr("x2", axisX)
        .attr("y1", ty)
        .attr("y2", ty)
        .attr("stroke", "var(--tufte-rule)")
        .attr("stroke-width", 0.8);
      hdrLeftG
        .append("text")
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
    hdrRightG
      .append("line")
      .attr("x1", 0.5)
      .attr("x2", 0.5)
      .attr("y1", BAR_BASE_Y - BAR_MAX_H - 12)
      .attr("y2", -4)
      .attr("stroke", "var(--tufte-rule)")
      .attr("stroke-width", 0.8)
      .attr("stroke-dasharray", "3 3");
    bodyRightG
      .append("line")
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
    hdrRightG
      .append("text")
      .attr("x", excW + 12)
      .attr("y", -12)
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.05em")
      .text(state.metric === "cost_usd" ? "Median ($/1k)" : "Median (min–max)");
    hdrRightG
      .append("text")
      .attr("x", excW + 128)
      .attr("y", -12)
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "10.5px")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.05em")
      .text("1-Word");
  } else {
    hdrRightG
      .append("text")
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
  bodyRightG
    .append("text")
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
    const listW = colsList.length * cellW;
    if (listW > 0 && !isTokenMetric) {
      targetG
        .append("line")
        .attr("x1", 0)
        .attr("x2", listW)
        .attr("y1", BAR_BASE_Y)
        .attr("y2", BAR_BASE_Y)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
    }

    const barW = Math.min(28, cellW - 22);
    const items = targetG
      .selectAll("g.col-metric")
      .data(colsList)
      .join("g")
      .attr("class", (d) => (d.is_top_word ? "col-metric is-top-word-col" : "col-metric"))
      .attr("data-col-idx", (_, i) => i);

    if (!isTokenMetric) {
      items
        .append("rect")
        .attr("x", (_, i) => i * cellW + (cellW - barW) / 2)
        .attr("y", (d) => BAR_BASE_Y - (d.count / maxColCount) * BAR_MAX_H)
        .attr("width", barW)
        .attr("height", (d) => Math.max(d.count > 0 ? 2 : 0, (d.count / maxColCount) * BAR_MAX_H))
        .attr("fill", (d) => roleColor(d));

      items
        .append("text")
        .attr("x", (_, i) => i * cellW + cellW / 2)
        .attr("y", (d) => BAR_BASE_Y - (d.count / maxColCount) * BAR_MAX_H - 4)
        .attr("text-anchor", "middle")
        .attr("class", "direct-label muted")
        .style("font-family", "var(--tufte-sans)")
        .style("font-size", compact ? "9.5px" : "10.5px")
        .text((d) => (d.count > 0 ? `${d.count} (${Math.round(d.share * 100)}%)` : ""));
    } else {
      items.each(function (d, i) {
        const g = d3.select(this);
        const cx = i * cellW + cellW / 2;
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
          .on("mousemove", (evt) => showTooltip(evt, formatStatsTooltip(d.label, s, state.metric)))
          .on("focus", (evt) => showTooltip(evt, formatStatsTooltip(d.label, s, state.metric)))
          .on("mouseleave", hideTooltip)
          .on("blur", hideTooltip);

        g.append("line")
          .attr("x1", cx)
          .attr("x2", cx)
          .attr("y1", colYPos(s.max))
          .attr("y2", colYPos(s.min))
          .attr("stroke", color)
          .attr("stroke-opacity", 0.55)
          .attr("stroke-width", 1);

        g.append("line")
          .attr("x1", cx)
          .attr("x2", cx)
          .attr("y1", colYPos(s.q3))
          .attr("y2", colYPos(s.q1))
          .attr("stroke", color)
          .attr("stroke-width", 3.5);

        const medY = colYPos(s.median);
        g.append("circle")
          .attr("cx", cx)
          .attr("cy", medY)
          .attr("r", 3.4)
          .attr("fill", color)
          .attr("stroke", "var(--tufte-bg)")
          .attr("stroke-width", 0.8);

        g.append("text")
          .attr("x", cx + 5)
          .attr("y", medY)
          .attr("dy", "0.32em")
          .attr("class", "direct-label muted")
          .style("font-family", "var(--tufte-sans)")
          .style("font-size", compact ? "9px" : "10px")
          .text(formatMetricCompact(s.median, state.metric));
      });
    }

    targetG
      .selectAll("text.col-hdr")
      .data(colsList)
      .join("text")
      .attr("x", (_, i) => i * cellW + cellW / 2)
      .attr("y", -12)
      .attr("text-anchor", "middle")
      .attr("class", (d) => {
        const base = d.kind === "word" ? "direct-label col-hdr" : "direct-label muted col-hdr";
        return d.is_top_word ? `${base} is-top-word-col` : base;
      })
      .style("font-size", `${colHeaderFontSize}px`)
      .style("font-style", (d) => (d.is_top_word || d.kind === "other" ? "italic" : "normal"))
      .text((d) => truncateLabel(d.label, 11));
  }

  function drawBodyGroup(targetG, colsList) {
    targetG
      .selectAll("text.col-total")
      .data(colsList)
      .join("text")
      .attr("x", (_, i) => i * cellW + cellW / 2)
      .attr("y", gridH + 18)
      .attr("text-anchor", "middle")
      .attr("class", "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "11px")
      .text((d) => `${d.count}/${totals.trial_count}`);

    rows.forEach((row, rIdx) => {
      const ry = rIdx * cellH;
      colsList.forEach((col, cIdx) => {
        const cell = row.cells ? row.cells[col.key] : null;
        const count = cell ? cell.count : 0;
        const cx = cIdx * cellW;

        const fill = cell ? cellFill(col, cell.share) : "transparent";
        const ink = cell ? contrastInk(fill) : "var(--tufte-rule)";

        const cellG = targetG
          .append("g")
          .attr("class", cell ? "matrix-cell is-occupied" : "matrix-cell")
          .attr("transform", `translate(${cx},${ry})`)
          .style("cursor", cell ? "pointer" : "default");

        cellG
          .append("rect")
          .attr("x", 3)
          .attr("y", 2)
          .attr("width", cellW - 6)
          .attr("height", cellH - 4)
          .attr("fill", fill);

        cellG
          .append("text")
          .attr("x", cellW / 2)
          .attr("y", cellH / 2)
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
            .on("click", () => showCellSidenote(row, col, cell, onReset));
        }
      });
    });

    const topIdx = colsList.findIndex((c) => c.is_top_word);
    if (topIdx >= 0) {
      targetG
        .append("rect")
        .attr("class", "intro-col-highlight")
        .attr("x", topIdx * cellW + 1)
        .attr("y", 0)
        .attr("width", cellW - 2)
        .attr("height", gridH)
        .attr("fill", "none")
        .attr("pointer-events", "none");
    }
  }

  drawHeaderGroup(hdrWordsG, leftCols);
  drawHeaderGroup(hdrRightG, excCols);
  drawBodyGroup(bodyWordsG, leftCols);
  drawBodyGroup(bodyRightG, excCols);

  const matchedLabSet = new Set((state.snapshotSummary && state.snapshotSummary.matchedLabs) || []);

  rows.forEach((row, rIdx) => {
    const ry = rIdx * cellH;

    if (rIdx > 0 && rIdx % ROW_DIVIDER_EVERY === 0) {
      bodyLeftG
        .append("line")
        .attr("x1", 4)
        .attr("x2", marginLeft)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
      bodyWordsG
        .append("line")
        .attr("x1", 0)
        .attr("x2", wordsFullW)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
      bodyRightG
        .append("line")
        .attr("x1", 0)
        .attr("x2", rightW - 12)
        .attr("y1", ry)
        .attr("y2", ry)
        .attr("stroke", "var(--tufte-rule-subtle)")
        .attr("stroke-width", 0.8);
    }

    const lineageLabel = row._lineageDisplay || formatRowLineage(row);
    const rowLabelGroup = bodyLeftG
      .append("g")
      .attr("class", "row-label-group")
      .attr("data-has-top-word", String(row.top_word_share > 0))
      .attr("tabindex", 0)
      .attr("role", "button")
      .attr("aria-label", `${row.display_name} (${lineageLabel}) — inspect Condition spec`)
      .style("cursor", "pointer");

    rowLabelGroup
      .append("rect")
      .attr("x", 0)
      .attr("y", ry)
      .attr("width", marginLeft - 4)
      .attr("height", cellH)
      .attr("fill", "transparent");

    if (compact) {
      rowLabelGroup
        .append("text")
        .attr("x", 4)
        .attr("y", ry + 11)
        .attr("dy", "0.32em")
        .attr("text-anchor", "start")
        .attr("class", "direct-label muted row-lineage-label")
        .attr("data-matched-lab", String(matchedLabSet.has(row._labDisplay)))
        .style("font-family", "var(--tufte-sans)")
        .style("font-size", "9.5px")
        .text(truncateLabel(lineageLabel, 18));

      rowLabelGroup
        .append("text")
        .attr("x", 4)
        .attr("y", ry + 24)
        .attr("dy", "0.32em")
        .attr("text-anchor", "start")
        .attr("class", "direct-label row-model-label")
        .style("font-family", "var(--tufte-mono)")
        .style("font-size", "10px")
        .text(truncateLabel(row.display_name, 19));
    } else {
      rowLabelGroup
        .append("text")
        .attr("x", 4)
        .attr("y", ry + cellH / 2)
        .attr("dy", "0.35em")
        .attr("text-anchor", "start")
        .attr("class", "direct-label muted row-lineage-label")
        .attr("data-matched-lab", String(matchedLabSet.has(row._labDisplay)))
        .style("font-family", "var(--tufte-sans)")
        .style("font-size", "10.5px")
        .text(truncateLabel(lineageLabel, 11));

      rowLabelGroup
        .append("text")
        .attr("x", marginLeft - 10)
        .attr("y", ry + cellH / 2)
        .attr("dy", "0.35em")
        .attr("text-anchor", "end")
        .attr("class", "direct-label row-model-label")
        .style("font-family", "var(--tufte-mono)")
        .style("font-size", "11px")
        .text(truncateLabel(row.display_name, 31));
    }

    const rowTip = `${row.display_name} (${lineageLabel})\n${formatConditionSummary(row)}`;
    rowLabelGroup
      .on("mousemove", (evt) => showTooltip(evt, rowTip))
      .on("focus", (evt) => showTooltip(evt, rowTip))
      .on("mouseleave", hideTooltip)
      .on("blur", hideTooltip)
      .on("click", () => showConditionSidenote(row, onReset))
      .on("keydown", (evt) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          showConditionSidenote(row, onReset);
        }
      });

    if (isTokenMetric) {
      const rs = row.token_stats;
      if (rs) {
        bodyRightG
          .append("text")
          .attr("x", excW + 52)
          .attr("y", ry + cellH / 2)
          .attr("dy", "0.35em")
          .attr("text-anchor", "end")
          .attr("class", "direct-label muted")
          .style("font-family", "var(--tufte-mono)")
          .style("font-size", "10.5px")
          .text(formatMetricCompact(rs.median, state.metric));

        const wg = bodyRightG
          .append("g")
          .attr("transform", `translate(${excW + 60},${ry + cellH / 2})`)
          .style("cursor", "default")
          .on("mousemove", (evt) => showTooltip(evt, formatStatsTooltip(row.display_name, rs, state.metric)))
          .on("mouseleave", hideTooltip);

        wg.append("rect")
          .attr("x", -2)
          .attr("y", -cellH / 2)
          .attr("width", WHISKER_W + 4)
          .attr("height", cellH)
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
        bodyRightG
          .append("text")
          .attr("x", excW + 52)
          .attr("y", ry + cellH / 2)
          .attr("dy", "0.35em")
          .attr("text-anchor", "end")
          .attr("class", "direct-label muted")
          .style("font-size", "11px")
          .text("—");
      }
    }

    const ratePct = Math.round(row.one_word_rate * 100);
    bodyRightG
      .append("text")
      .attr("x", isTokenMetric ? excW + 128 : excW + 14)
      .attr("y", ry + cellH / 2)
      .attr("dy", "0.35em")
      .attr("class", row.one_word_rate < 1 ? "direct-label" : "direct-label muted")
      .style("font-family", "var(--tufte-sans)")
      .style("font-size", "11px")
      .style("fill", row.one_word_rate < 1 ? "var(--tufte-exception)" : null)
      .text(`${row.one_word_count}/${row.trial_count} (${ratePct}%)`);
  });

  if (state.selectedSidenote) {
    const sel = state.selectedSidenote;
    let matchedRow = rows.find((r) => r.condition_id === sel.conditionId);
    if (!matchedRow && sel.fromExcerpt && state.snapshot?.rows) {
      matchedRow = getActivePromptRows(state.snapshot).find((r) => r.condition_id === sel.conditionId);
    }
    let restored = false;
    if (matchedRow) {
      if (sel.type === "row") {
        showConditionSidenote(matchedRow, onReset);
        restored = true;
      } else if (sel.type === "cell") {
        const matchedCol =
          columns.find((c) => c.key === sel.colKey) ||
          (sel.colKey?.startsWith("word:") ? { key: sel.colKey, label: sel.colKey.slice(5) } : null);
        const matchedCell = matchedRow.cells && matchedRow.cells[sel.colKey];
        if (matchedCol && matchedCell) {
          showCellSidenote(matchedRow, matchedCol, matchedCell, onReset, { fromExcerpt: sel.fromExcerpt });
          restored = true;
        }
      }
    }
    if (!restored && isMobileSheetViewport() && isMobileSheetOpen()) {
      closeMobileSheet({ clearSelection: false });
    }
  } else if (isMobileSheetViewport() && isMobileSheetOpen()) {
    closeMobileSheet({ clearSelection: false });
  }

  ensureMatrixResizeObserver(root);
}

export function renderCompanionTable(view) {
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
        ${flatRows
      .map(
        ({ row, trial, isFirstInRow }, idx) => `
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
        `
      )
      .join("")}
      </tbody>
    </table>
  `;
}
