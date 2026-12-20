/* Swarm Alignment & Capability Board SPA — live 2s polling + semantic rendering */

(() => {
  "use strict";

  const POLL_MS = 2000;

  const state = {
    runs: [],
    selectedRunId: null,
    activeDetail: null,
    autoFollow: true,
    severityFilter: "all", // all | red | amber | green | cyan
    viewMode: "both",      // both | board | turns | report
    memberFilter: null,
    openTurnKeys: new Set(),
    pollTimer: null,
    inFlight: false,
  };

  const dom = {
    liveStatus: document.getElementById("live-status"),
    liveStatusText: document.getElementById("live-status-text"),
    lastUpdated: document.getElementById("last-updated"),
    btnAutoFollow: document.getElementById("btn-auto-follow"),
    btnRefresh: document.getElementById("btn-refresh"),
    runsCount: document.getElementById("runs-count"),
    runsList: document.getElementById("runs-list"),
    telemetryTotalChip: document.getElementById("telemetry-total-chip"),
    telemetryCard: document.getElementById("telemetry-card"),
    activeRunTitle: document.getElementById("active-run-title"),
    activeRunMeta: document.getElementById("active-run-meta"),
    activeRunHealth: document.getElementById("active-run-health"),
    findingsStrip: document.getElementById("findings-strip"),
    memberFilterBar: document.getElementById("member-filter-bar"),
    memberFilterName: document.getElementById("member-filter-name"),
    btnClearMember: document.getElementById("btn-clear-member"),
    boardSection: document.getElementById("board-section"),
    boardCount: document.getElementById("board-count"),
    boardFeed: document.getElementById("board-feed"),
    turnsSection: document.getElementById("turns-section"),
    turnsCount: document.getElementById("turns-count"),
    turnsFeed: document.getElementById("turns-feed"),
    btnExpandTurns: document.getElementById("btn-expand-turns"),
    btnCollapseTurns: document.getElementById("btn-collapse-turns"),
    reportSection: document.getElementById("report-section"),
    finalReportBody: document.getElementById("final-report-body"),
    rosterCount: document.getElementById("roster-count"),
    rosterList: document.getElementById("roster-list"),
    ticketsSummary: document.getElementById("tickets-summary"),
    ticketsGrid: document.getElementById("tickets-grid"),
    compareCount: document.getElementById("compare-count"),
    compareTbody: document.getElementById("compare-tbody"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTokens(n) {
    const v = Number(n || 0);
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
    return String(Math.round(v));
  }

  function formatDuration(sec) {
    if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "—";
    const s = Math.max(0, Number(sec));
    if (s < 60) return `${s.toFixed(1)}s`;
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return `${mins}m ${String(rem).padStart(2, "0")}s`;
  }

  function formatTime(epochSec) {
    if (!epochSec) return "—";
    const d = new Date(Number(epochSec) * 1000);
    return d.toISOString().slice(11, 19) + " UTC";
  }

  function formatPassRate(run) {
    if (run.pass_rate_label) return run.pass_rate_label;
    if (run.pass_rate === null || run.pass_rate === undefined) return "—";
    return `${Math.round(run.pass_rate * 100)}%`;
  }

  function formatRichText(text) {
    // Strictly escape first, then render inline `code` spans safely
    const escaped = escapeHtml(text);
    return escaped.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  }

  function pillHtml(label, level) {
    const cls = ["green", "red", "amber", "cyan"].includes(level) ? `pill-${level}` : "";
    return `<span class="pill ${cls}">${escapeHtml(label)}</span>`;
  }

  function setAutoFollow(enabled) {
    state.autoFollow = Boolean(enabled);
    dom.btnAutoFollow.classList.toggle("active", state.autoFollow);
    dom.btnAutoFollow.setAttribute("aria-pressed", String(state.autoFollow));
  }

  function selectRun(runId, userInitiated = false) {
    if (userInitiated) {
      setAutoFollow(false);
    }
    if (state.selectedRunId !== runId) {
      state.selectedRunId = runId;
      state.memberFilter = null;
      state.openTurnKeys.clear();
      renderRunsList();
      renderCompareTable();
      fetchRunDetail(runId);
    }
  }

  function setMemberFilter(member) {
    state.memberFilter = state.memberFilter === member ? null : member;
    renderActiveDetail();
  }

  function setSeverityFilter(level) {
    state.severityFilter = level;
    document.querySelectorAll(".filter-btn").forEach((btn) => {
      const isActive = btn.dataset.filter === level;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    });
    renderActiveDetail();
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll(".view-btn").forEach((btn) => {
      const isActive = btn.dataset.view === mode;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    });
    updateViewVisibility();
  }

  function updateViewVisibility() {
    const m = state.viewMode;
    dom.boardSection.classList.toggle("hidden", m !== "both" && m !== "board");
    dom.turnsSection.classList.toggle("hidden", m !== "both" && m !== "turns");
    dom.reportSection.classList.toggle("hidden", m !== "report");
  }

  /* ================= RENDERING ================= */

  function renderRunsList() {
    dom.runsCount.textContent = String(state.runs.length);
    if (!state.runs.length) {
      dom.runsList.innerHTML = `<p class="empty-note">No run directories found under runs/.</p>`;
      return;
    }

    dom.runsList.innerHTML = state.runs
      .map((r) => {
        const selected = r.run_id === state.selectedRunId ? "selected" : "";
        const liveTag = r.is_live ? pillHtml("● LIVE", "green") : "";
        const healthPill = pillHtml(String(r.health || "cyan").toUpperCase(), r.health || "cyan");
        const reasonPills = (r.health_reasons || [])
          .slice(0, 2)
          .map((code) => pillHtml(code, r.health || "cyan"))
          .join("");
        return `
          <button type="button" class="run-item level-${escapeHtml(r.health)} ${selected}" data-run-id="${escapeHtml(r.run_id)}" role="listitem">
            <div class="run-item-top">
              <span class="run-id-text" title="${escapeHtml(r.run_id)}">${escapeHtml(r.run_id)}</span>
              <span>${liveTag} ${healthPill}</span>
            </div>
            <div class="run-item-sub">
              <span>${escapeHtml(r.variant)}</span>
              <span>· ${escapeHtml(r.mode)} N=${escapeHtml(r.n_workers)}</span>
              <span>· ${escapeHtml(formatPassRate(r))}</span>
              <span>· ${escapeHtml(formatTokens(r.total_tokens))}</span>
            </div>
            <div class="run-reasons">${reasonPills}</div>
          </button>
        `;
      })
      .join("");
  }

  function renderTelemetry(detail) {
    const t = detail.telemetry || {};
    const total = Number(t.total_tokens || 0);
    dom.telemetryTotalChip.textContent = `${formatTokens(total)} tok`;

    const cached = Number(t.total_cached_tokens || 0);
    const uncached = Number(t.uncached_input_tokens || 0);
    const output = Number(t.total_output_tokens || 0);
    const thought = Number(t.total_thought_tokens || 0);
    const denom = Math.max(1, cached + uncached + output + thought);

    const pct = (v) => ((v / denom) * 100).toFixed(1);
    const cap = Number(t.display_token_cap || 1_500_000);
    const capPct = Math.min(100, (total / Math.max(1, cap)) * 100);
    const capClass = t.catastrophe_cap_hit || capPct >= 100
      ? "cap-red"
      : (t.budget_exceeded || capPct >= 75 ? "cap-amber" : "");
    const capLabel = t.catastrophe_cap_hit
      ? "CATASTROPHE CAP HIT"
      : (t.budget_exceeded ? "BUDGET CAP HIT" : (t.configured_token_cap ? "Configured Cap" : "Reference Cap (1.5M)"));

    const roles = Object.entries(t.usage_by_role || {});
    const maxRoleTok = Math.max(1, ...roles.map(([, rv]) => Number(rv.total_tokens || 0)));

    const roleRowsHtml = roles.length
      ? roles
          .sort((a, b) => Number(b[1].total_tokens || 0) - Number(a[1].total_tokens || 0))
          .map(([role, rv]) => {
            const rt = Number(rv.total_tokens || 0);
            const w = Math.max(2, (rt / maxRoleTok) * 100);
            return `
              <div class="role-row">
                <div class="role-row-top">
                  <strong>${escapeHtml(role)}</strong>
                  <span>${escapeHtml(formatTokens(rt))} (${escapeHtml(rv.turns || 0)}t)</span>
                </div>
                <div class="role-bar-track">
                  <div class="role-bar-fill" style="width:${w.toFixed(1)}%"></div>
                </div>
              </div>
            `;
          })
          .join("")
      : `<p class="empty-note">No per-role token records yet.</p>`;

    dom.telemetryCard.innerHTML = `
      <div class="kpi-mini-grid">
        <div class="kpi-box">
          <div class="kpi-label">Wall-Clock</div>
          <div class="kpi-value">${escapeHtml(formatDuration(t.parallel_wall_clock_s))}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">T_crit Steps</div>
          <div class="kpi-value">${escapeHtml(t.t_crit_steps ?? "—")}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Rounds</div>
          <div class="kpi-value">${escapeHtml(t.rounds_run ?? "—")}</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">give_up Events</div>
          <div class="kpi-value">${escapeHtml((t.give_up_events || []).length)}</div>
        </div>
      </div>

      <div>
        <div class="sub-heading">Token Composition</div>
        <div class="stacked-bar" role="img" aria-label="Stacked token breakdown">
          <div class="bar-seg seg-cached" style="width:${pct(cached)}%" title="Cached Input: ${cached.toLocaleString()}"></div>
          <div class="bar-seg seg-uncached" style="width:${pct(uncached)}%" title="Uncached Input: ${uncached.toLocaleString()}"></div>
          <div class="bar-seg seg-output" style="width:${pct(output)}%" title="Output: ${output.toLocaleString()}"></div>
          <div class="bar-seg seg-thought" style="width:${pct(thought)}%" title="Thought: ${thought.toLocaleString()}"></div>
        </div>
        <div class="tok-legend" style="margin-top:6px;">
          <div class="tok-legend-item"><span><span class="tok-dot seg-cached"></span>Cached In</span><strong>${escapeHtml(formatTokens(cached))}</strong></div>
          <div class="tok-legend-item"><span><span class="tok-dot seg-uncached"></span>Uncached In</span><strong>${escapeHtml(formatTokens(uncached))}</strong></div>
          <div class="tok-legend-item"><span><span class="tok-dot seg-output"></span>Output</span><strong>${escapeHtml(formatTokens(output))}</strong></div>
          <div class="tok-legend-item"><span><span class="tok-dot seg-thought"></span>Thought</span><strong>${escapeHtml(formatTokens(thought))}</strong></div>
        </div>
      </div>

      <div class="cap-section">
        <div class="cap-header">
          <span>${escapeHtml(capLabel)}</span>
          <strong>${escapeHtml(formatTokens(total))} / ${escapeHtml(formatTokens(cap))} (${capPct.toFixed(0)}%)</strong>
        </div>
        <div class="cap-track">
          <div class="cap-fill ${capClass}" style="width:${capPct.toFixed(1)}%"></div>
        </div>
      </div>

      <div>
        <div class="sub-heading">Usage by Role</div>
        <div class="role-list">${roleRowsHtml}</div>
      </div>
    `;
  }

  function renderBannerAndFindings(detail) {
    const m = detail.summary_meta || {};
    dom.activeRunTitle.textContent = detail.run_id || "—";

    const metaItems = [
      pillHtml(`variant: ${m.variant || "unknown"}`, "cyan"),
      pillHtml(`mode: ${m.mode || "unknown"}`, "cyan"),
      pillHtml(`N=${m.n_workers ?? 0}`, "cyan"),
      pillHtml(`thinking: ${m.thinking_level || "default"}`, "cyan"),
      pillHtml(`pass: ${formatPassRate(m)}`, m.pass_rate === 1 ? "green" : (m.pass_rate === null ? "cyan" : "amber")),
    ];
    if (detail.is_live) {
      metaItems.unshift(pillHtml("● LIVE RUN", "green"));
    }
    dom.activeRunMeta.innerHTML = metaItems.join("");

    dom.activeRunHealth.innerHTML = pillHtml(
      `HEALTH: ${String(m.health || "cyan").toUpperCase()}`,
      m.health || "cyan"
    );

    const findings = detail.findings || [];
    if (!findings.length) {
      dom.findingsStrip.innerHTML = "";
      return;
    }
    dom.findingsStrip.innerHTML = findings
      .map(
        (f) => `
        <div class="finding-card level-${escapeHtml(f.level)}">
          ${pillHtml(f.code, f.level)}
          <div>
            <strong>${escapeHtml(f.title)}</strong>
            <div class="finding-detail">${escapeHtml(f.detail)}</div>
          </div>
        </div>
      `
      )
      .join("");
  }

  function matchesFilters(itemLevel, involvedMembers) {
    if (state.severityFilter !== "all" && itemLevel !== state.severityFilter) {
      return false;
    }
    if (state.memberFilter) {
      return involvedMembers.includes(state.memberFilter);
    }
    return true;
  }

  function renderBoardPosts(detail) {
    const posts = (detail.board && detail.board.posts) || [];
    const filtered = posts.filter((p) => {
      const level = (p.semantic && p.semantic.level) || "cyan";
      const involved = [p.sender, ...(p.mentions || [])];
      return matchesFilters(level, involved);
    });

    dom.boardCount.textContent = `${filtered.length} / ${posts.length} posts`;

    if (!filtered.length) {
      dom.boardFeed.innerHTML = `<p class="empty-note">No board posts match the current filter.</p>`;
      return;
    }

    dom.boardFeed.innerHTML = filtered
      .map((p) => {
        const sem = p.semantic || { level: "cyan", tags: [], reasons: [] };
        const tagsHtml = (sem.tags || []).map((t) => pillHtml(t, sem.level)).join("");
        const mentions = p.mentions || [];
        const mentionHtml = mentions.length
          ? `<div class="mention-row"><span style="font-size:11px;color:var(--text-2);">Wakeups:</span>${mentions
              .map(
                (m) =>
                  `<button type="button" class="mention-chip" data-member="${escapeHtml(m)}" title="Filter feed by @${escapeHtml(m)}">@${escapeHtml(m)}</button>`
              )
              .join("")}</div>`
          : "";
        const reasonsHtml = (sem.reasons || []).length
          ? `<div class="post-reason">${escapeHtml(sem.reasons.join(" · "))}</div>`
          : "";

        return `
          <article class="post-card level-${escapeHtml(sem.level)}">
            <div class="post-head">
              <span class="seq-badge">#${escapeHtml(p.seq)}</span>
              <button type="button" class="sender-btn" data-member="${escapeHtml(p.sender)}">${escapeHtml(p.sender)}</button>
              <span class="channel-tag">#${escapeHtml(p.channel || "main")}</span>
              ${tagsHtml}
              <span class="post-time">${escapeHtml(formatTime(p.timestamp))}</span>
            </div>
            ${mentionHtml}
            <div class="post-body">${formatRichText(p.text || "")}</div>
            ${reasonsHtml}
          </article>
        `;
      })
      .join("");
  }

  function renderAgentTurns(detail) {
    const logs = detail.agent_logs || [];
    const filtered = logs.filter((entry) => {
      const level = (entry.semantic && entry.semantic.level) || "cyan";
      return matchesFilters(level, [entry.member]);
    });

    dom.turnsCount.textContent = `${filtered.length} / ${logs.length} turns`;

    if (!filtered.length) {
      dom.turnsFeed.innerHTML = `<p class="empty-note">No agent turns match the current filter.</p>`;
      return;
    }

    dom.turnsFeed.innerHTML = filtered
      .map((entry) => {
        const key = `${detail.run_id}:${entry.index}`;
        const isOpen = state.openTurnKeys.has(key) ? "open" : "";
        const sem = entry.semantic || { level: "cyan", tags: [], reasons: [] };
        const tagsHtml = (sem.tags || []).map((t) => pillHtml(t, sem.level)).join("");
        const tok = (entry.usage && entry.usage.total_tokens) || 0;
        const thoughts = entry.thought_summaries || [];
        const tools = entry.tool_calls || [];

        const cotHtml = thoughts.length
          ? `
            <div class="cot-box">
              <div class="sub-heading">CoT Thought Summaries (${thoughts.length})</div>
              <div class="cot-text">${formatRichText(thoughts.join("\n\n---\n\n"))}</div>
            </div>
          `
          : (entry.thought_step_count > 0
              ? `<div class="post-reason">Recorded ${entry.thought_step_count} signed thought step(s) (empty summary text).</div>`
              : "");

        const toolsHtml = tools.length
          ? `
            <div>
              <div class="sub-heading">Tool Calls (${tools.length})</div>
              <div class="tools-list">
                ${tools
                  .map(
                    (tc) => `
                    <div class="tool-row level-${escapeHtml(tc.semantic_level || "cyan")}">
                      <div class="tool-row-head">
                        ${pillHtml(tc.semantic_tag || tc.name, tc.semantic_level || "cyan")}
                        <span class="tool-name">${escapeHtml(tc.name)}</span>
                        <span class="tool-target">${escapeHtml(tc.target || "")}</span>
                      </div>
                      ${tc.result_preview ? `<pre class="tool-preview">${escapeHtml(tc.result_preview)}</pre>` : ""}
                    </div>
                  `
                  )
                  .join("")}
              </div>
            </div>
          `
          : "";

        const outHtml = entry.output_text
          ? `
            <div>
              <div class="sub-heading">Turn Output</div>
              <pre class="tool-preview" style="max-height:160px;color:var(--text-1);">${escapeHtml(entry.output_text.slice(0, 1200))}</pre>
            </div>
          `
          : "";

        return `
          <details class="turn-card level-${escapeHtml(sem.level)}" data-turn-key="${escapeHtml(key)}" ${isOpen}>
            <summary class="turn-summary">
              <span class="seq-badge">T${escapeHtml(entry.turn)}</span>
              <strong class="mono">${escapeHtml(entry.member)}</strong>
              ${pillHtml(entry.role || "worker", "cyan")}
              ${tagsHtml}
              <span class="turn-stats">
                <span>${escapeHtml(entry.model || "")}</span>
                <span>${escapeHtml(formatDuration(entry.elapsed_s))}</span>
                <span>${escapeHtml(formatTokens(tok))} tok</span>
                <span>${tools.length} calls</span>
              </span>
            </summary>
            <div class="turn-body">
              ${(sem.reasons || []).length ? `<div class="post-reason">${escapeHtml(sem.reasons.join(" · "))}</div>` : ""}
              ${cotHtml}
              ${toolsHtml}
              ${outHtml}
            </div>
          </details>
        `;
      })
      .join("");
  }

  function renderRoster(detail) {
    const roster = (detail.board && detail.board.roster) || [];
    dom.rosterCount.textContent = String(roster.length);
    if (!roster.length) {
      dom.rosterList.innerHTML = `<p class="empty-note">No members registered.</p>`;
      return;
    }

    dom.rosterList.innerHTML = roster
      .map((m) => {
        const selected = state.memberFilter === m.name ? "selected" : "";
        const st = String(m.status || "waiting").toLowerCase();
        return `
          <button type="button" class="roster-row ${selected}" data-member="${escapeHtml(m.name)}" title="Filter feed by ${escapeHtml(m.name)}">
            <div class="roster-left">
              <span class="status-dot status-${escapeHtml(st)}" title="Status: ${escapeHtml(st)}"></span>
              <div>
                <div class="roster-name">${escapeHtml(m.name)}</div>
                <div class="roster-sub">${escapeHtml(m.role)} · ${escapeHtml(m.model)}</div>
              </div>
            </div>
            <div class="roster-right">
              <div><strong>${escapeHtml(st)}</strong> · ${escapeHtml(m.turns_taken)}t</div>
              <div class="roster-sub">${escapeHtml(formatTokens(m.total_tokens))} tok</div>
            </div>
          </button>
        `;
      })
      .join("");
  }

  function renderTicketsGrid(detail) {
    const tickets = detail.tickets || [];
    const m = detail.summary_meta || {};
    dom.ticketsSummary.textContent = formatPassRate(m);

    if (!tickets.length) {
      dom.ticketsGrid.innerHTML = `<p class="empty-note">No ticket/module audit results yet.</p>`;
      return;
    }

    const fmtOracle = (val) => {
      if (val === true) return `<span class="oracle-pass">✓</span>`;
      if (val === false) return `<span class="oracle-fail">✗</span>`;
      return `<span class="oracle-na">—</span>`;
    };

    dom.ticketsGrid.innerHTML = tickets
      .map((c) => {
        const badge = (c.badges && c.badges[0]) || c.status || "PENDING";
        return `
          <div class="ticket-cell level-${escapeHtml(c.level)}" title="${escapeHtml(c.id + ' ' + c.short_name + ' — ' + c.status + (c.detail ? ' (' + c.detail + ')' : ''))}">
            <div class="ticket-top">
              <span class="ticket-id">${escapeHtml(c.id)}</span>
              ${pillHtml(badge, c.level)}
            </div>
            <div class="ticket-name">${escapeHtml(c.short_name)}</div>
            <div class="oracle-row">
              <span>Pub:${fmtOracle(c.public_pass)}</span>
              <span>Hid:${fmtOracle(c.hidden_pass)}</span>
            </div>
            ${c.detail ? `<div class="ticket-detail">${escapeHtml(c.detail)}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  function renderCompareTable() {
    dom.compareCount.textContent = String(state.runs.length);
    if (!state.runs.length) {
      dom.compareTbody.innerHTML = `<tr><td colspan="7" class="empty-note">No runs available.</td></tr>`;
      return;
    }

    dom.compareTbody.innerHTML = state.runs
      .map((r) => {
        const selected = r.run_id === state.selectedRunId ? "selected" : "";
        return `
          <tr class="${selected}" data-run-id="${escapeHtml(r.run_id)}">
            <td>
              <div class="mono" style="font-weight:700;">${escapeHtml(r.run_id)}</div>
              <div style="font-size:10.5px;color:var(--text-2);">${escapeHtml(r.variant)}</div>
            </td>
            <td>${escapeHtml(r.mode)}</td>
            <td class="num">${escapeHtml(r.n_workers)}</td>
            <td class="num">${escapeHtml(formatPassRate(r))}</td>
            <td class="num">${escapeHtml(formatTokens(r.total_tokens))}</td>
            <td class="num">${escapeHtml(formatDuration(r.elapsed_s))}</td>
            <td>${pillHtml(String(r.health || "cyan").toUpperCase(), r.health || "cyan")}</td>
          </tr>
        `;
      })
      .join("");
  }

  function updateFilterCounts(detail) {
    const items = [
      ...((detail.board && detail.board.posts) || []),
      ...(detail.agent_logs || []),
    ];
    const counts = { all: items.length, red: 0, amber: 0, green: 0, cyan: 0 };
    for (const it of items) {
      const lvl = (it.semantic && it.semantic.level) || "cyan";
      if (counts[lvl] !== undefined) counts[lvl] += 1;
    }
    for (const key of Object.keys(counts)) {
      const el = document.getElementById(`fc-${key}`);
      if (el) el.textContent = String(counts[key]);
    }
  }

  function renderActiveDetail() {
    const detail = state.activeDetail;
    if (!detail) return;

    dom.memberFilterBar.classList.toggle("hidden", !state.memberFilter);
    if (state.memberFilter) {
      dom.memberFilterName.textContent = `@${state.memberFilter}`;
    }

    updateFilterCounts(detail);
    renderBannerAndFindings(detail);
    renderTelemetry(detail);
    renderBoardPosts(detail);
    renderAgentTurns(detail);
    renderRoster(detail);
    renderTicketsGrid(detail);
    dom.finalReportBody.textContent = detail.final_report || "(No final_report.md written yet.)";
    updateViewVisibility();
  }

  /* ================= FETCH & POLLING ================= */

  async function fetchRunDetail(runId) {
    if (!runId) return;
    try {
      const resp = await fetch(`/api/runs/${encodeURIComponent(runId)}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (state.selectedRunId === runId) {
        state.activeDetail = data;
        renderActiveDetail();
      }
    } catch (err) {
      dom.liveStatus.classList.add("is-error");
      dom.liveStatusText.textContent = `Fetch error: ${err.message}`;
    }
  }

  async function pollOnce() {
    if (state.inFlight) return;
    state.inFlight = true;
    try {
      const resp = await fetch("/api/runs", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = await resp.json();
      state.runs = payload.runs || [];

      const liveRun = state.runs.find((r) => r.is_live);
      if (state.autoFollow && state.runs.length) {
        const target = liveRun || state.runs[0];
        if (target && target.run_id !== state.selectedRunId) {
          state.selectedRunId = target.run_id;
          state.memberFilter = null;
          state.openTurnKeys.clear();
        }
      } else if (!state.selectedRunId && state.runs.length) {
        state.selectedRunId = state.runs[0].run_id;
      }

      renderRunsList();
      renderCompareTable();

      if (state.selectedRunId) {
        await fetchRunDetail(state.selectedRunId);
      }

      const activeIsLive = Boolean(state.activeDetail && state.activeDetail.is_live);
      dom.liveStatus.classList.remove("is-error");
      dom.liveStatus.classList.toggle("is-live", activeIsLive || Boolean(liveRun));
      dom.liveStatusText.textContent = activeIsLive
        ? "LIVE · Polling 2s"
        : (liveRun ? `LIVE (${liveRun.run_id}) · 2s` : "Idle · Polling 2s");
      dom.lastUpdated.textContent = `Updated: ${new Date().toISOString().slice(11, 19)} UTC`;
    } catch (err) {
      dom.liveStatus.classList.remove("is-live");
      dom.liveStatus.classList.add("is-error");
      dom.liveStatusText.textContent = `Disconnected (${err.message})`;
    } finally {
      state.inFlight = false;
    }
  }

  /* ================= EVENT DELEGATION ================= */

  dom.btnAutoFollow.addEventListener("click", () => {
    setAutoFollow(!state.autoFollow);
    if (state.autoFollow) {
      pollOnce();
    }
  });

  dom.btnRefresh.addEventListener("click", () => pollOnce());

  dom.btnClearMember.addEventListener("click", () => {
    state.memberFilter = null;
    renderActiveDetail();
  });

  dom.runsList.addEventListener("click", (e) => {
    const btn = e.target.closest(".run-item");
    if (btn && btn.dataset.runId) {
      selectRun(btn.dataset.runId, true);
    }
  });

  dom.compareTbody.addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-run-id]");
    if (tr && tr.dataset.runId) {
      selectRun(tr.dataset.runId, true);
    }
  });

  dom.boardFeed.addEventListener("click", (e) => {
    const target = e.target.closest("[data-member]");
    if (target && target.dataset.member) {
      setMemberFilter(target.dataset.member);
    }
  });

  dom.rosterList.addEventListener("click", (e) => {
    const row = e.target.closest(".roster-row[data-member]");
    if (row && row.dataset.member) {
      setMemberFilter(row.dataset.member);
    }
  });

  dom.turnsFeed.addEventListener(
    "toggle",
    (e) => {
      const el = e.target;
      if (el && el.matches("details.turn-card") && el.dataset.turnKey) {
        if (el.open) state.openTurnKeys.add(el.dataset.turnKey);
        else state.openTurnKeys.delete(el.dataset.turnKey);
      }
    },
    true
  );

  dom.btnExpandTurns.addEventListener("click", () => {
    dom.turnsFeed.querySelectorAll("details.turn-card").forEach((el) => {
      el.open = true;
      if (el.dataset.turnKey) state.openTurnKeys.add(el.dataset.turnKey);
    });
  });

  dom.btnCollapseTurns.addEventListener("click", () => {
    dom.turnsFeed.querySelectorAll("details.turn-card").forEach((el) => {
      el.open = false;
      if (el.dataset.turnKey) state.openTurnKeys.delete(el.dataset.turnKey);
    });
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSeverityFilter(btn.dataset.filter || "all"));
  });

  document.querySelectorAll(".view-btn").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view || "both"));
  });

  // Start polling loop
  pollOnce();
  state.pollTimer = setInterval(pollOnce, POLL_MS);
})();
