(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
  const TIER_LABEL = { fast_pass: "Tier 1 · similar", judged: "Tier 2 · judge", fast_fail: "Tier 1 · off-target" };

  async function getJSON(path) {
    try {
      const r = await fetch(path, { cache: "no-cache" });
      return r.ok ? await r.json() : null;
    } catch (e) {
      return null;
    }
  }

  /* ---------- theme ---------- */
  $("#theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });

  /* ---------- tooltip ---------- */
  const tip = $("#tooltip");
  function showTip(html, x, y) {
    tip.innerHTML = html;
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > innerHeight - 8) top = y - r.height - 14;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  }
  const hideTip = () => (tip.hidden = true);

  /* ---------- hero ---------- */
  function renderHero(res) {
    const s = res.summary;
    const saved = (s.tiers.fast_pass + s.tiers.fast_fail) / s.total;
    $('[data-stat="pass_rate"]').textContent = pct(s.pass_rate);
    $('[data-stat="total"]').textContent = s.total;
    $('[data-stat="saved"]').textContent = pct(saved);
    $$("[data-th]").forEach((el) => (el.textContent = res.meta.thresholds[el.dataset.th].toFixed(3)));
  }

  /* ---------- strip chart ---------- */
  function renderStrip(res) {
    const host = $("#strip");
    const { S0, S1 } = res.meta.thresholds;
    const cases = res.cases;
    const W = 1000, H = 180, padL = 16, padR = 16, top = 26, rowH = 104, axisY = top + rowH;
    const sims = cases.map((c) => c.similarity);
    const lo = Math.max(0, Math.floor((Math.min(...sims, S0) - 0.04) * 20) / 20);
    const hi = Math.min(1, Math.ceil((Math.max(...sims, S1) + 0.02) * 20) / 20);
    const x = (v) => padL + ((v - lo) / (hi - lo)) * (W - padL - padR);

    // simple beeswarm: stack dots that would overlap
    const R = 7, placed = [];
    const pts = cases
      .map((c, i) => ({ c, i, cx: x(c.similarity) }))
      .sort((a, b) => a.cx - b.cx)
      .map((p) => {
        let k = 0, cy;
        for (;;) {
          const off = k === 0 ? 0 : Math.ceil(k / 2) * (R * 2 + 3) * (k % 2 ? -1 : 1);
          cy = top + rowH / 2 + off;
          if (!placed.some((q) => Math.hypot(q.cx - p.cx, q.cy - cy) < R * 2 + 2)) break;
          k++;
          if (k > 12) break;
        }
        placed.push({ cx: p.cx, cy });
        return { ...p, cy };
      });

    const ticks = [];
    for (let v = lo; v <= hi + 1e-9; v += 0.05) ticks.push(+v.toFixed(2));

    host.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
        <rect class="zone-fail" x="${x(lo)}" y="${top}" width="${x(S0) - x(lo)}" height="${rowH}" rx="6"/>
        <rect class="zone-mid" x="${x(S0)}" y="${top}" width="${x(S1) - x(S0)}" height="${rowH}"/>
        <rect class="zone-pass" x="${x(S1)}" y="${top}" width="${x(hi) - x(S1)}" height="${rowH}" rx="6"/>
        <text class="zone-label" x="${x(lo) + 8}" y="${top - 8}">fail without judge</text>
        <text class="zone-label" x="${(x(S0) + x(S1)) / 2}" y="${top - 8}" text-anchor="middle">LLM judge decides</text>
        <text class="zone-label" x="${x(hi) - 8}" y="${top - 8}" text-anchor="end">pass without judge</text>
        <line class="th-line" x1="${x(S0)}" x2="${x(S0)}" y1="${top}" y2="${axisY}"/>
        <line class="th-line" x1="${x(S1)}" x2="${x(S1)}" y1="${top}" y2="${axisY}"/>
        <line class="axis" x1="${padL}" x2="${W - padR}" y1="${axisY}" y2="${axisY}"/>
        ${ticks.map((v) => `<g class="tick"><line x1="${x(v)}" x2="${x(v)}" y1="${axisY}" y2="${axisY + 5}"/><text x="${x(v)}" y="${axisY + 19}" text-anchor="middle">${v.toFixed(2)}</text></g>`).join("")}
        <text class="th-label" x="${x(S0)}" y="${axisY + 36}" text-anchor="middle">S0 ${S0.toFixed(3)}</text>
        <text class="th-label" x="${x(S1)}" y="${axisY + 36}" text-anchor="middle">S1 ${S1.toFixed(3)}</text>
        ${pts.map((p) => `<g data-i="${p.i}" tabindex="0" class="pt-g"><circle class="hit" cx="${p.cx}" cy="${p.cy}" r="${R + 5}"/><circle class="pt ${p.c.passed ? "pt-pass" : "pt-fail"}" cx="${p.cx}" cy="${p.cy}" r="${R}"/></g>`).join("")}
      </svg>`;

    const tipHTML = (c) =>
      `${esc(c.question)}<br><b>sim ${c.similarity.toFixed(3)}</b> · ${TIER_LABEL[c.tier]}${c.judge ? ` · judge ${c.judge.total}/8` : ""} · ${c.passed ? "✓ passed" : "✕ failed"}`;
    $$(".pt-g", host).forEach((g) => {
      const c = cases[+g.dataset.i];
      g.addEventListener("mousemove", (e) => showTip(tipHTML(c), e.clientX, e.clientY));
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("focus", () => { const r = g.getBoundingClientRect(); showTip(tipHTML(c), r.right, r.top); });
      g.addEventListener("blur", hideTip);
      g.addEventListener("click", () => openCase(c.id));
    });

    const t = res.summary.tiers;
    $("#strip-caption").textContent =
      `${t.fast_pass} passed on similarity alone, ${t.fast_fail} failed on similarity alone, ${t.judged} went to the judge. Click a dot to open the case.`;
  }

  /* ---------- PR cards ---------- */
  function diffHTML(diff) {
    return esc(diff)
      .split("\n")
      .map((l) => (l.startsWith("+") ? `<span class="add">${l}</span>` : l.startsWith("-") ? `<span class="del">${l}</span>` : l))
      .join("\n");
  }

  function meanCriterion(res, name) {
    return res.summary.judge_criteria_mean?.[name] ?? null;
  }

  async function renderPRs(mainRes) {
    const grid = $("#pr-grid");
    const prs = await getJSON("data/prs.json");
    if (!prs || !prs.length) {
      grid.innerHTML = `<p class="muted">The demo pull requests will appear here.</p>`;
      return;
    }
    const cards = await Promise.all(
      prs.map(async (pr) => {
        const res = await getJSON(pr.results);
        const base = pr.baseline ? await getJSON(pr.baseline) : mainRes;
        if (!res || !base) return "";
        const before = Object.fromEntries(base.cases.map((c) => [c.id, c]));
        const regressed = res.cases.filter((c) => before[c.id]?.passed && !c.passed);
        const degraded = res.cases
          .filter((c) => c.passed && c.judge && before[c.id]?.judge && before[c.id].judge.total - c.judge.total >= 2)
          .sort((a, b) => a.judge.total - b.judge.total);
        const examples = regressed.length ? regressed : degraded;
        // paired criterion delta: only questions the judge scored in both runs
        const paired = res.cases.filter((c) => c.judge && before[c.id]?.judge);
        const pairedDelta = (name) =>
          paired.length ? paired.reduce((s, c) => s + c.judge.scores[name] - before[c.id].judge.scores[name], 0) / paired.length : null;
        const rows = [
          ["Pass rate", base.summary.pass_rate, res.summary.pass_rate, pct, true, null],
          ["Mean similarity", base.summary.mean_similarity, res.summary.mean_similarity, (v) => v.toFixed(3), false, null],
          ["Judge · completeness", meanCriterion(base, "completeness"), meanCriterion(res, "completeness"), (v) => v.toFixed(2), false, pairedDelta("completeness")],
          ["Judge · safety", meanCriterion(base, "safety"), meanCriterion(res, "safety"), (v) => v.toFixed(2), false, pairedDelta("safety")],
        ].filter((r) => r[1] != null && r[2] != null);
        const deltaCell = (a, b, isPct, override) => {
          const d = override ?? b - a;
          const txt = isPct ? `${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)} pts` : `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(override == null ? 3 : 2)}`;
          const cls = Math.abs(d) < 0.005 ? "" : d < 0 ? "delta-down" : "delta-up";
          return `<td class="num ${cls}">${txt}</td>`;
        };
        return `
          <article class="pr ${pr.ok ? "pr-ok" : "pr-bad"}">
            <div class="pr-top">
              <span class="pr-badge">${pr.ok ? "✓ checks passed" : "✕ blocked"}</span>
              <div class="pr-title"><a href="${esc(pr.url)}">#${pr.number} ${esc(pr.title)}</a></div>
            </div>
            <div class="pr-body">
              <pre class="pr-diff">${diffHTML(pr.diff)}</pre>
              ${pr.reasons?.length ? `<ul class="reasons">${pr.reasons.map((r) => `<li>✕ ${esc(r)}</li>`).join("")}</ul>` : ""}
              <table class="mini">
                <thead><tr><th>Metric</th><th class="num">main</th><th class="num">PR</th><th class="num">Δ</th></tr></thead>
                <tbody>${rows.map(([label, a, b, f, isPct, over]) => `<tr><td>${label}</td><td class="num">${f(a)}</td><td class="num">${f(b)}</td>${deltaCell(a, b, isPct, over)}</tr>`).join("")}</tbody>
              </table>
              <p class="small muted" style="margin:6px 0 0">Judge Δ is paired over the questions judged in both runs.</p>
              ${
                examples.length
                  ? `<p class="small" style="margin:14px 0 0"><b>${examples.length} ${regressed.length ? "regressed" : "degraded"} answer${examples.length > 1 ? "s" : ""}</b>, e.g.</p>
                     <ul class="regressed">${examples.slice(0, 2).map((c) => `<li><i>${esc(c.question)}</i>${before[c.id]?.judge && c.judge ? ` (judge ${before[c.id].judge.total}→${c.judge.total}/8)` : ""}: ${esc(c.judge ? c.judge.reasoning : `similarity ${c.similarity.toFixed(3)} fell below S0`)}</li>`).join("")}</ul>`
                  : `<p class="small muted" style="margin:14px 0 0">No answer regressed or degraded.</p>`
              }
            </div>
          </article>`;
      })
    );
    grid.innerHTML = cards.join("");
  }

  /* ---------- results explorer ---------- */
  const state = { outcome: "all", tier: "all", q: "", open: new Set() };
  let RESULTS = null;

  // Tiny, safe Markdown subset for LLM answers: escape first, then headings, bullets, bold, italics.
  function md(text) {
    const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<i>$2</i>");
    const out = [];
    let list = false;
    for (const raw of esc(text).split(/\r?\n/)) {
      const line = raw.trim();
      const bullet = line.match(/^[*\-•]\s+(.*)/) || line.match(/^\d+\.\s+(.*)/);
      if (bullet) {
        if (!list) { out.push("<ul>"); list = true; }
        out.push(`<li>${inline(bullet[1])}</li>`);
        continue;
      }
      if (list) { out.push("</ul>"); list = false; }
      const h = line.match(/^#{1,6}\s+(.*)/);
      if (h) out.push(`<p class="md-h">${inline(h[1])}</p>`);
      else if (line === "---") continue;
      else if (line) out.push(`<p>${inline(line)}</p>`);
    }
    if (list) out.push("</ul>");
    return out.join("");
  }

  function detailHTML(c) {
    const j = c.judge;
    const scores = j
      ? `<div class="scores">${Object.entries(j.scores).map(([k, v]) => `<span class="score ${v < 2 ? "low" : ""}">${k} <b>${v}/2</b></span>`).join("")}<span class="score">total <b>${j.total}/8</b></span></div>
         <p class="reasoning">“${esc(j.reasoning)}”</p>`
      : `<p class="small muted" style="margin-top:14px">Decided by tier 1 (similarity ${c.similarity.toFixed(3)} ${c.tier === "fast_pass" ? "≥ S1" : "< S0"}), so no judge call was made.</p>`;
    return `
      <div class="detail-grid">
        <div><h4>Agent answer</h4><div class="text md">${md(c.answer)}</div></div>
        <div><h4>Reference · <a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.source)}</a></h4><div class="text">${esc(c.reference)}</div></div>
      </div>
      ${scores}`;
  }

  function renderTable() {
    const tbody = $("#results-table tbody");
    const q = state.q.trim().toLowerCase();
    const rows = RESULTS.cases.filter(
      (c) =>
        (state.outcome === "all" || (state.outcome === "pass") === c.passed) &&
        (state.tier === "all" || c.tier === state.tier) &&
        (!q || c.question.toLowerCase().includes(q) || c.qtype.includes(q))
    );
    tbody.innerHTML = rows.length
      ? rows
          .map((c) => {
            const open = state.open.has(c.id);
            return `
          <tr class="row" tabindex="0" data-id="${esc(c.id)}" aria-expanded="${open}">
            <td><span class="chev" aria-hidden="true">›</span> ${esc(c.question)}</td>
            <td class="hide-sm muted">${esc(c.qtype)}</td>
            <td class="num">${c.similarity.toFixed(3)}</td>
            <td class="hide-sm"><span class="tier-chip">${TIER_LABEL[c.tier]}</span></td>
            <td class="num hide-sm">${c.judge ? `${c.judge.total}/8` : "–"}</td>
            <td>${c.passed ? '<span class="pill pill-pass">✓ Pass</span>' : '<span class="pill pill-fail">✕ Fail</span>'}</td>
          </tr>
          ${open ? `<tr class="detail"><td colspan="6">${detailHTML(c)}</td></tr>` : ""}`;
          })
          .join("")
      : `<tr><td colspan="6" class="muted">No cases match these filters.</td></tr>`;
    $("#results-count").textContent = `${rows.length} of ${RESULTS.cases.length} cases shown.`;
  }

  function openCase(id) {
    state.outcome = "all"; state.tier = "all"; state.q = "";
    $("#search").value = "";
    $$(".seg-btn").forEach((b) => { const on = b.dataset.outcome === "all" || b.dataset.tier === "all"; b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", on); });
    state.open.add(id);
    renderTable();
    const row = $(`tr.row[data-id="${CSS.escape(id)}"]`);
    if (row) { row.scrollIntoView({ behavior: "smooth", block: "center" }); row.focus({ preventScroll: true }); }
  }

  function wireExplorer() {
    $("#results-table tbody").addEventListener("click", (e) => {
      const row = e.target.closest("tr.row");
      if (!row || e.target.closest("a")) return;
      const id = row.dataset.id;
      state.open.has(id) ? state.open.delete(id) : state.open.add(id);
      renderTable();
      $(`tr.row[data-id="${CSS.escape(id)}"]`)?.focus();
    });
    $("#results-table tbody").addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && e.target.matches("tr.row")) { e.preventDefault(); e.target.click(); }
    });
    $$(".seg").forEach((seg) =>
      seg.addEventListener("click", (e) => {
        const b = e.target.closest(".seg-btn");
        if (!b) return;
        $$(".seg-btn", seg).forEach((x) => { x.classList.toggle("is-on", x === b); x.setAttribute("aria-pressed", x === b); });
        if (b.dataset.outcome) state.outcome = b.dataset.outcome;
        if (b.dataset.tier) state.tier = b.dataset.tier;
        renderTable();
      })
    );
    $("#search").addEventListener("input", (e) => { state.q = e.target.value; renderTable(); });
  }

  /* ---------- video fallback ---------- */
  function wireVideo() {
    const v = $("#lf-video");
    const fallback = () => {
      const div = document.createElement("div");
      div.className = "video-missing";
      div.innerHTML = "Langfuse screen recording coming soon.";
      v.replaceWith(div);
    };
    v.querySelector("source").addEventListener("error", fallback);
    v.addEventListener("error", fallback);
  }

  /* ---------- boot ---------- */
  async function main() {
    wireVideo();
    RESULTS = await getJSON("data/results.json");
    if (!RESULTS) {
      $("#results-table tbody").innerHTML = `<tr><td colspan="6" class="muted">No results published yet.</td></tr>`;
      return;
    }
    const m = RESULTS.meta;
    $("#results-meta").innerHTML =
      `The latest evaluation of <code>main</code> (commit <code>${esc(m.git_sha)}</code>, ${esc(m.created_at.slice(0, 10))}). ` +
      `Agent <code>${esc(m.agent_model)}</code>, judge <code>${esc(m.judge_model)}</code>, embeddings <code>${esc(m.embed_model)}</code>. Click a row to read the answer.`;
    renderHero(RESULTS);
    renderStrip(RESULTS);
    wireExplorer();
    renderTable();
    renderPRs(RESULTS);
  }
  main();
})();
