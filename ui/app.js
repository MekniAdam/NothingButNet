/* Front end for app.py. All numbers come from its API (model calls, run folders, data files). */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p, d = 1) => (p == null ? "–" : `${(p * 100).toFixed(d)}%`);
const fx = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const VAL = "2024-25";

// Team primary colours for the score-bug stripes only.
const TEAM = {
  ATL: "#C8102E", BOS: "#007A33", BKN: "#000000", CHA: "#1D1160", CHI: "#CE1141", CLE: "#860038",
  DAL: "#00538C", DEN: "#0E2240", DET: "#C8102E", GSW: "#1D428A", HOU: "#CE1141", IND: "#002D62",
  LAC: "#1D428A", LAL: "#552583", MEM: "#5D76A9", MIA: "#98002E", MIL: "#00471B", MIN: "#0C2340",
  NOP: "#0C2340", NYK: "#006BB6", OKC: "#007AC1", ORL: "#0077C0", PHI: "#006BB6", PHX: "#1D1160",
  POR: "#C8102E", SAC: "#5A2D81", SAS: "#C4CED4", TOR: "#CE1141", UTA: "#002B5C", WAS: "#002B5C",
};
const inkOn = (hex) => {
  const n = parseInt(hex.slice(1), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  return (0.299 * r + 0.587 * g + 0.114 * b) > 160 ? "#0e0f11" : "#ffffff";
};

// Player headshots, loaded from the NBA's CDN by player ID. Initials show if there is no photo.
const initials = (name) => String(name || "").split(/\s+/).filter(Boolean).map((w) => w[0]).slice(0, 2).join("").toUpperCase();
function face(id, name, size = "") {
  const img = id ? `<img src="https://cdn.nba.com/headshots/nba/latest/260x190/${encodeURIComponent(id)}.png" alt="" loading="lazy" onerror="this.remove()">` : "";
  return `<span class="face${size ? ` face-${size}` : ""}" data-i="${esc(initials(name))}" aria-hidden="true">${img}</span>`;
}

// Maths
// Normal CDF via erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7)
function erf(x) {
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const cdf = (x, mu, sd) => 0.5 * (1 + erf((x - mu) / (sd * Math.SQRT2)));
const pOver = (line, m) => 1 - cdf(line, m.mu, m.sigma);

// Api
async function api(path) {
  const res = await fetch(`/api/${path}`);
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok || (data && data.error)) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}
let errTimer;
function showError(msg) {
  const el = $("#error");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(errTimer);
  errTimer = setTimeout(() => (el.hidden = true), 7000);
}

// State
const S = {
  status: null, bets: null, runs: null, calib: null, sigma: null,
  player: null, games: [], gameId: null, pred: null,
  line: null, lineSrc: null, srcLine: null, market: null,
  betsFilter: { q: "", game: "", status: "all", sort: "edge", dir: -1 },
};

// Router
const VIEWS = ["predict", "bets", "experimental", "runs", "pipeline"];
function parseHash() {
  const [name, qs] = location.hash.slice(1).split("?");
  return { view: VIEWS.includes(name) ? name : "predict", params: new URLSearchParams(qs || "") };
}
async function route() {
  const { view, params } = parseHash();
  VIEWS.forEach((v) => ($(`#view-${v}`).hidden = v !== view));
  $$(".tabs a").forEach((a) => { if (a.dataset.tab !== view) a.removeAttribute("aria-current"); else a.setAttribute("aria-current", "page"); });
  try {
    if (view === "predict") await showPredict(params);
    if (view === "bets") await showBets();
    if (view === "experimental") await showExperimental();
    if (view === "runs") await showRuns();
    if (view === "pipeline") await showPipeline();
  } catch (e) { showError(e.message); }
}
function setHash(view, params) {
  const qs = params ? `?${new URLSearchParams(params)}` : "";
  const h = `#${view}${qs}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}

// Status bar
async function loadStatus() {
  S.status = await api("status");
  const c = S.status.counts;
  $('[data-count="lines"]').textContent = c.lines || "";
  $('[data-count="runs"]').textContent = c.runs || "";
  $('[data-count="pipeline"]').textContent = `${c.built}/${c.steps}`;
  const short = (r) => (r ? r.slice(0, 16).replace("_", " ").replace(/ (\d\d)-(\d\d)$/, " $1:$2") : "none");
  $("#provenance").innerHTML = `val <b>${VAL}</b> · LSTM <b>${esc(short(S.status.latest.lstm))}</b> · baseline <b>${esc(short(S.status.latest.baseline))}</b>`;
}

// Predict
let searchTimer;
async function showPredict(params) {
  const pid = params.get("player"), gid = params.get("game"), line = params.get("line");
  if (pid && S.player && String(S.player.player_id) === pid && gid === S.gameId && S.pred) {
    if (line) setLine(parseFloat(line), "user");
    return;
  }
  if (pid) return selectPlayer({ player_id: +pid }, gid, line ? parseFloat(line) : null);
  if (S.pred) return;                               // keep the current pick
  // First visit: open on a real logged line if there is one, else the most recent player.
  setLoading(true);
  try {
    const bets = await getBets().catch(() => null);
    const first = bets && bets.rows.find((r) => r.lstm != null);
    if (first) return await selectPlayer({ player_id: first.player_id }, first.game_id, first.line);
    const players = await api("players?q=");
    if (players[0]) await selectPlayer(players[0]);
  } finally { setLoading(false); }
}

function setLoading(on) { $("#loading").hidden = !on; }

async function selectPlayer(p, gameId = null, line = null) {
  setLoading(true);
  try {
    const games = await api(`games?player_id=${p.player_id}`);
    S.games = games;
    S.player = p;
    $("#player-results").innerHTML = "";
    const gid = gameId || (games[0] && games[0].game_id);
    if (!gid) throw new Error("No games found for this player");
    await selectGame(gid, line);
  } finally { setLoading(false); }
}

async function selectGame(gameId, line = null) {
  const pred = await api(`predict?player_id=${S.player.player_id}&game_id=${gameId}`);
  S.pred = pred; S.gameId = gameId;
  S.player = { player_id: pred.player_id, name: pred.name };
  $("#player-q").value = pred.name;
  // Line source: a logged market line for this player-game wins, else the proxy line.
  const bets = await getBets().catch(() => null);
  const logged = bets && bets.rows.find((r) => r.player_id === pred.player_id && r.game_id === gameId);
  S.market = logged || null;
  if (logged) { S.srcLine = logged.line; S.lineSrc = "market"; }
  else { S.srcLine = pred.proxy_line; S.lineSrc = "proxy"; }
  renderGames();
  renderBug();
  renderFacts();
  setLine(line != null ? line : S.srcLine, line != null && line !== S.srcLine ? "user" : S.lineSrc);
}

function setLine(v, src) {
  if (v == null || Number.isNaN(v)) return;
  v = Math.max(0, Math.min(80, Math.round(v * 2) / 2));
  S.line = v;
  const kind = src || (v === S.srcLine ? S.lineSrc : "user");
  $("#line-num").value = v.toFixed(1);
  $("#line-reset").disabled = v === S.srcLine;
  const hint = {
    market: `Logged consensus line from ${S.market ? S.market.n_books : "?"} books (match_lines.py).`,
    proxy: "Proxy line: the player's 10-game scoring average rounded to 0.5. No logged line for this game.",
    user: `Your line. Reset returns to the ${S.lineSrc === "market" ? "logged consensus" : "proxy"} line ${fx(S.srcLine)}.`,
  }[kind];
  $("#line-hint").textContent = hint;
  $("#bug-line-val") && ($("#bug-line-val").textContent = v.toFixed(1));
  $("#bug-line-src") && ($("#bug-line-src").textContent = kind === "market" ? "Line · market" : kind === "proxy" ? "Line · proxy" : "Line · yours");
  // Market and result apply to both models, so they go in the line box.
  const p = S.pred, refs = [];
  if (S.market && v === S.market.line) refs.push(`market <b>${pct(S.market.p_market)}</b> over · ${S.market.n_books} books`);
  if (p.actual != null) refs.push(`actual <b class="act">${p.actual}</b> · ${p.actual > v ? "over" : p.actual < v ? "under" : "push"}`);
  $("#bug-line-ref") && ($("#bug-line-ref").innerHTML = refs.join(" · ") || (kind === "proxy" ? "10-game avg, rounded" : "&nbsp;"));
  renderSizeRun();
  renderHalves();
  renderRecent();
  setHash("predict", { player: S.pred.player_id, game: S.gameId, ...(kind === "user" ? { line: v } : {}) });
}

function renderGames() {
  const up = S.games.filter((g) => g.status === "upcoming"), pl = S.games.filter((g) => g.status === "played");
  const item = (g) => `<li><button type="button" data-game="${esc(g.game_id)}" aria-current="${g.game_id === S.gameId}">
      <span>${esc(g.date.slice(5).replace("-", "/"))} · ${g.home ? "vs" : "@"} ${esc(g.opp)}</span>
      <span class="meta">${g.status === "played" ? `${g.pts} pts` : (S.bets && S.bets.rows.some((r) => r.player_id === S.pred.player_id && r.game_id === g.game_id) ? "line logged" : "upcoming")}</span>
    </button></li>`;
  $("#game-list").innerHTML =
    (up.length ? `<li class="grp">Upcoming</li>${up.map(item).join("")}` : "") +
    (pl.length ? `<li class="grp">Played</li>${pl.map(item).join("")}` : "");
}

function renderBug() {
  const p = S.pred;
  const team = p.team, opp = p.opp;
  const tc = TEAM[team] || "#33373d", oc = TEAM[opp] || "#33373d";
  const when = p.status === "upcoming"
    ? (p.tipoff_utc ? new Date(p.tipoff_utc).toLocaleString([], { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : p.date)
    : new Date(`${p.date}T12:00:00`).toLocaleDateString([], { weekday: "short", month: "short", day: "numeric", year: "numeric" });
  const state = p.status === "upcoming" ? `<span class="chip chip-ir">Upcoming</span>`
    : `<span class="chip">${esc(p.split)} · ${esc(p.season)}</span>`;
  $("#bug").innerHTML = `
    <div class="bug-team" style="background:${tc};color:${inkOn(tc)}">${esc(team)}</div>
    <div class="bug-team opp" style="background:${oc};color:${inkOn(oc)}"><small>${p.home ? "vs" : "@"}</small>${esc(opp)}</div>
    <div class="bug-mid">${face(p.player_id, p.name, "lg")}<div class="bug-who"><strong>${esc(p.name)}</strong><span class="when"><span>${esc(when)}</span>${state}</span></div></div>
    <div class="bug-line"><span id="bug-line-src">Line</span><b id="bug-line-val">${fx(S.line)}</b><em id="bug-line-ref"></em></div>`;
}

function massRow(m, maxK) {
  const out = [];
  for (let k = 0; k <= maxK; k++) {
    const lo = k === 0 ? -Infinity : k - 0.5, hi = k === maxK ? Infinity : k + 0.5;
    out.push((hi === Infinity ? 1 : cdf(hi, m.mu, m.sigma)) - (lo === -Infinity ? 0 : cdf(lo, m.mu, m.sigma)));
  }
  return out;
}

function renderSizeRun() {
  const p = S.pred, L = p.lstm, B = p.baseline, line = S.line;
  const tops = [L.mu + 3 * L.sigma, B ? B.mu + 3 * B.sigma : 0, (p.actual ?? 0) + 2, line + 3, 30];
  const maxK = Math.min(70, Math.ceil(Math.max(...tops)));
  const N = maxK + 1;
  const rows = [{ key: "l", name: "LSTM", m: L, rgb: "255,75,43" }];
  if (B) rows.push({ key: "b", name: "Baseline", m: B, rgb: "91,96,104" });
  rows.forEach((r) => (r.mass = massRow(r.m, maxK)));
  const peak = Math.max(...rows.flatMap((r) => r.mass));
  const cols = `repeat(${N}, minmax(0, 1fr))`;
  const pos = (v) => `${((v + 0.5) / N) * 100}%`;
  const fill = (r, k) => {
    const a = (0.07 + 0.93 * (r.mass[k] / peak)).toFixed(3);
    if (k > line) return `rgba(${r.rgb},${a})`;
    if (k === line) return `repeating-linear-gradient(135deg, rgba(${r.rgb},${a}) 0 4px, rgba(185,190,197,${a}) 4px 8px)`;
    // Under the line: same shading as the over side, but hatched so it doesn't
    // look like the baseline's colour.
    return `repeating-linear-gradient(135deg, rgba(122,128,137,${a}) 0 3px, rgba(122,128,137,${(a * 0.35).toFixed(3)}) 3px 6px)`;
  };
  // The slider spans the same -0.5 .. maxK+0.5 range as the cells, so the thumb lines up with them.
  const rng = $("#line-range");
  rng.min = -0.5; rng.max = maxK + 0.5; rng.value = line;
  rng.style.setProperty("--fill", `${((line + 0.5) / N) * 100}%`);
  let html = "";
  rows.forEach((r, i) => {
    html += `<div class="sr-label ${r.key}">${r.name}</div><div class="sr-row" style="grid-template-columns:${cols}">`;
    for (let k = 0; k < N; k++) {
      html += `<div class="sr-cell${p.actual === k || (k === maxK && p.actual > maxK) ? " actual" : ""}" data-k="${k}" style="background:${fill(r, k)}"></div>`;
    }
    if (i === 0) html += `<div class="sr-stamp-tag" style="left:${pos(line)}">${line.toFixed(1)}</div>`;
    html += `<div class="sr-stamp" style="left:${pos(line)}"></div>`;
    if (i === rows.length - 1 && p.actual != null) html += `<div class="sr-actual-tag" style="left:${pos(Math.min(p.actual, maxK))}">Actual ${p.actual}</div>`;
    html += `</div>`;
  });
  html += `<div class="lbl-spacer"></div><div class="sr-axis" style="grid-template-columns:${cols}${p.actual != null ? ";margin-top:20px" : ""}">`;
  for (let k = 0; k < N; k++) html += `<span>${k % 5 === 0 ? (k === maxK ? `${k}+` : k) : ""}</span>`;
  html += `</div>`;
  const el = $("#sizerun");
  el.innerHTML = html;
  el.setAttribute("aria-label", `Points distribution. LSTM gives ${pct(pOver(line, L))} over ${line}${B ? `, baseline ${pct(pOver(line, B))}` : ""}.`);
  $("#legend-actual").hidden = p.actual == null;
  el._rows = rows; el._maxK = maxK;
}

function renderHalves() {
  const p = S.pred, line = S.line;
  const half = (m, title, chip) => {
    if (!m) return `<h3>${title}</h3><p class="na">Not enough history for the baseline's rolling features (needs 3+ games of every input).</p>`;
    const po = pOver(line, m);
    return `<h3>${title}<span class="chip">${chip}</span></h3>
      <div class="p-big"><b>${(po * 100).toFixed(1)}%</b><span>over ${line.toFixed(1)}</span></div>
      <div class="pbar" aria-hidden="true"><i style="width:${(po * 100).toFixed(2)}%"></i></div>
      <dl><div><dt>Under</dt><dd>${pct(1 - po)}</dd></div><div><dt>μ points</dt><dd>${fx(m.mu)}</dd></div><div><dt>σ points</dt><dd>${fx(m.sigma)}</dd></div></dl>`;
  };
  $("#half-lstm").innerHTML = half(p.lstm, "LSTM", "per-game σ");
  $("#half-base").innerHTML = half(p.baseline, "Baseline", "fixed σ");
}

function renderFacts() {
  const c = S.pred.context, p = S.pred;
  const f = [
    ["10-game average", c.pts_roll10 != null ? `${fx(c.pts_roll10)} pts` : "–"],
    ["Rest days", c.rest_days != null ? `${fx(c.rest_days, 0)}${c.rest_days >= 7 ? "+" : ""}` : "–"],
    ["Back-to-back", c.b2b ? "Yes" : "No"],
    ["Opponent def. rating", fx(c.opp_def_rtg)],
    ["Opponent pace", fx(c.opp_pace)],
    ["Career games before", c.games_played],
  ];
  $("#facts").innerHTML = f.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("");
}

function renderRecent() {
  const r = S.pred.recent, line = S.line;
  if (!r.length) { $("#recent").innerHTML = `<p class="sub">No earlier games.</p>`; $("#recent-sub").textContent = ""; return; }
  const over = r.filter((g) => g.pts > line).length;
  $("#recent-sub").textContent = `${over} of ${r.length} over ${line.toFixed(1)}`;
  const W = Math.max(300, $("#recent").clientWidth || 500), H = 150, top = 20, base = 128, n = r.length;
  const max = Math.max(10, line + 2, ...r.map((g) => g.pts));
  const y = (v) => base - (v / max) * (base - top);
  const slot = W / n, bw = Math.min(44, slot - 8);
  const ly = y(line);
  const pos = (g, i) => ({ x: i * slot + (slot - bw) / 2, ty: y(g.pts) - 5 });
  // bars, then the line (white outline so it shows over dark bars), then labels
  let s = r.map((g, i) => {
    const { x } = pos(g, i), cls = g.pts > line ? "bar-o" : "bar-u";
    return `<rect class="${cls}" x="${x}" y="${y(g.pts)}" width="${bw}" height="${Math.max(2, base - y(g.pts))}" rx="3"><title>${esc(g.date)} ${g.home ? "vs" : "@"} ${esc(g.opp)}: ${g.pts} pts in ${fx(g.min, 0)} min</title></rect>`;
  }).join("");
  s += `<line x1="0" x2="${W}" y1="${ly}" y2="${ly}" stroke="#fff" stroke-width="4.5"/><line class="rule" x1="0" x2="${W}" y1="${ly}" y2="${ly}"/>`;
  s += r.map((g, i) => {
    let { x, ty } = pos(g, i);
    if (Math.abs(ty - 5 - ly) < 10) ty = g.pts > line ? ly - 9 : ly + 19;   // keep labels clear of the line
    return `<text class="pts" x="${x + bw / 2}" y="${ty}" text-anchor="middle">${g.pts}</text>
      <text class="opp" x="${x + bw / 2}" y="${base + 16}" text-anchor="middle">${slot < 44 ? esc(g.opp) : `${g.home ? "" : "@"}${esc(g.opp)}`}</text>`;
  }).join("");
  $("#recent").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${over} of the last ${n} games went over ${line}">${s}</svg>`;
}

function wirePredict() {
  const q = $("#player-q"), list = $("#player-results");
  q.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const v = q.value.trim();
    if (v.length < 2) { list.innerHTML = ""; return; }
    searchTimer = setTimeout(async () => {
      try {
        const res = await api(`players?q=${encodeURIComponent(v)}`);
        list.innerHTML = res.length ? res.map((p) => `<li><button type="button" role="option" data-player="${p.player_id}">
            <span class="who">${face(p.player_id, p.name)}<span>${esc(p.name)}</span></span><span class="meta">${esc(p.team)} · ${esc(p.last_game.slice(0, 4))}</span></button></li>`).join("")
          : `<li class="sub" style="padding:8px 10px">No player matches "${esc(v)}".</li>`;
      } catch (e) { showError(e.message); }
    }, 160);
  });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { const b = $("button", list); if (b) b.click(); }
    if (e.key === "Escape") list.innerHTML = "";
  });
  list.addEventListener("click", (e) => {
    const b = e.target.closest("[data-player]");
    if (b) selectPlayer({ player_id: +b.dataset.player }).catch((err) => showError(err.message));
  });
  $("#game-list").addEventListener("click", (e) => {
    const b = e.target.closest("[data-game]");
    if (b && b.dataset.game !== S.gameId) selectGame(b.dataset.game).catch((err) => showError(err.message));
  });
  $("#line-range").addEventListener("input", (e) => setLine(parseFloat(e.target.value)));
  $("#line-num").addEventListener("change", (e) => setLine(parseFloat(e.target.value)));
  $("#line-reset").addEventListener("click", () => setLine(S.srcLine, S.lineSrc));

  const tip = $("#tip"), sr = $("#sizerun");
  sr.addEventListener("mousemove", (e) => {
    const c = e.target.closest(".sr-cell");
    if (!c || !sr._rows) { tip.hidden = true; return; }
    const k = +c.dataset.k, maxK = sr._maxK;
    const lab = k === 0 ? "0 or fewer" : k === maxK ? `${k}+` : `${k}`;
    tip.innerHTML = `<b>${lab} pts</b> · ${sr._rows.map((r) => `${r.name} ${pct(r.mass[k])}`).join(" · ")}`;
    tip.hidden = false;
    const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${x}px`; tip.style.top = `${e.clientY + 16}px`;
  });
  sr.addEventListener("mouseleave", () => (tip.hidden = true));
}

// Bets
async function getBets() {
  if (!S.bets) S.bets = await api("bets");
  return S.bets;
}

async function showBets() {
  const b = await getBets();
  const s = b.summary;
  if (!s) {
    $("#bets-sub").textContent = "No logged lines yet.";
    $("#scoreline").innerHTML = "";
    $("#bets-table tbody").innerHTML = "";
    $("#bets-empty").hidden = false;
    $("#bets-empty").innerHTML = `<b>No lines logged</b>Run <code>python log_lines.py</code> before tip-off, then <code>python match_lines.py</code>.`;
    return;
  }
  const last = s.last_snapshot ? new Date(s.last_snapshot).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "–";
  $("#bets-sub").textContent = `${s.total} logged consensus lines across ${s.games} games · last snapshot ${last} · ${b.source ? b.source.path : ""}`;
  const rec = (r) => r.settled ? `${r.wins}–${r.settled - r.wins}<small>${pct(r.wins / r.settled)} of ${r.settled}</small>` : null;
  const cell = (cls, label, r) => {
    const v = rec(r);
    return `<div class="${cls}${v ? "" : " wait"}"><dt>${label}</dt><dd>${v || "No settled lines yet"}</dd></div>`;
  };
  $("#scoreline").innerHTML = `<div><dt>Lines</dt><dd>${s.total}<small>${s.pending} pending · ${s.settled} settled</small></dd></div>
    ${cell("l", "LSTM record", s.lstm)}${cell("b", "Baseline record", s.baseline)}${cell("m", "Market favourite", s.market)}`;

  const games = [...new Map(b.rows.map((r) => [r.game_id, r.matchup || r.game_id])).entries()];
  const sel = $("#bets-game");
  if (!sel.options.length) {
    sel.innerHTML = `<option value="">All games (${games.length})</option>` + games.map(([id, m]) => `<option value="${esc(id)}">${esc(m)}</option>`).join("");
  }
  renderBetsTable();
  showSuggest().catch((e) => showError(e.message));
}

// Suggested bets
const money = (v) => (v == null ? "–" : `${v < 0 ? "−" : "+"}$${Math.abs(v).toFixed(2)}`);
const amer = (a) => (a > 0 ? `+${a}` : `${a}`);
const decOf = (a) => (a > 0 ? 1 + a / 100 : 1 + 100 / Math.abs(a));
async function showSuggest() {
  const model = S.sgModel || "blend";
  S.sg = S.sg || {};
  if (!S.sg[model]) S.sg[model] = await api(`suggest?model=${model}`);
  const x = S.sg[model];
  const sel = $("#suggest-model");
  if (!sel.options.length) sel.innerHTML = Object.entries(x.models).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  sel.value = model;
  const r = x.record;
  $("#suggest-record").innerHTML = r && r.bets
    ? `On settled lines this rule picked <b>${r.bets}</b> bets: ${r.wins}–${r.losses}${r.pushes ? `–${r.pushes}` : ""}, profit <b>${r.profit >= 0 ? "+" : "−"}${Math.abs(r.profit).toFixed(2)} units</b> (ROI ${r.roi >= 0 ? "+" : ""}${(r.roi * 100).toFixed(1)}%) at 1 unit per bet.`
    : "No settled suggestions yet.";
  const upcoming = (S.sgView || "upcoming") === "upcoming";
  const now = Date.now();
  const rows = x.rows.filter((q) => upcoming
    ? q.pending && new Date(q.tipoff_utc).getTime() > now        // not tipped off yet
    : q.outcome != null && q.suggested);
  const books = x.books;
  const empty = $("#suggest-empty");
  empty.hidden = rows.length > 0;
  if (!rows.length) {
    $("#suggest-table").innerHTML = "";
    empty.innerHTML = upcoming
      ? `<b>No upcoming lines</b>Run <code>python daily.py</code> before tip-off (it logs today's lines and matches them).`
      : `<b>No settled suggestions yet</b>`;
    return;
  }
  $("#suggest-table").innerHTML = `<thead><tr><th>Player</th><th>Game</th><th>Pick</th><th>Best book</th>
      <th class="num">Model P(win)</th><th class="num">EV on $100</th><th class="num">Wins $100 pays</th>
      ${books.map((b) => `<th class="num">${esc(b.name)}</th>`).join("")}<th>Result</th></tr></thead><tbody>` +
    rows.map((q) => {
      const k = q.pick, side = k.side;
      const same = q.books.filter((b) => b.line === k.line);
      const best = Math.max(...same.map((b) => decOf(b[side])));
      const per = books.map((bk) => {
        const b = q.books.find((y) => y.book === bk.key);
        if (!b) return `<td class="num sub">–</td>`;
        const hi = (s2) => (b.line === k.line && s2 === side && decOf(b[s2]) === best ? "best" : "");
        return `<td class="num book${b.book === k.book ? " pick" : ""}"><span class="bl">${b.line.toFixed(1)}</span><span class="${hi("over")}">O ${amer(b.over)}</span><span class="${hi("under")}">U ${amer(b.under)}</span></td>`;
      }).join("");
      const res = q.outcome == null ? `<span class="result pend">${q.pending ? "Pending" : "–"}</span>`
        : q.outcome === "push" ? `<span class="result pend">Push · ${q.pts}</span>`
        : `<span class="result ${q.outcome === "win" ? "hit" : "miss"}">${q.outcome === "win" ? "Won" : "Lost"} · ${q.pts}</span>`;
      const bookName = (books.find((b) => b.key === k.book) || {}).name || k.book;
      return `<tr class="${q.suggested ? "" : "dim"}"><td class="name"><span class="who">${face(q.player_id, q.name)}${esc(q.name)}</span></td>
        <td class="sub">${esc(q.matchup || "")}</td>
        <td><b>${side === "over" ? "Over" : "Under"} ${k.line.toFixed(1)}</b>${q.suggested ? "" : ` <span class="chip">no +EV</span>`}</td>
        <td>${esc(bookName)} <b>${amer(k.price)}</b></td>
        <td class="num">${pct(k.p_win)}</td>
        <td class="num ${k.ev > 0 ? "pos" : "neg"}">${money(k.ev * 100)}</td>
        <td class="num">${money((k.dec - 1) * 100)}</td>${per}<td>${res}</td></tr>`;
    }).join("") + "</tbody>";
}
function wireSuggest() {
  $("#suggest-model").addEventListener("change", (e) => { S.sgModel = e.target.value; showSuggest().catch((err) => showError(err.message)); });
  $$("[data-sg]").forEach((b) => b.addEventListener("click", () => {
    S.sgView = b.dataset.sg;
    $$("[data-sg]").forEach((y) => y.setAttribute("aria-checked", String(y === b)));
    showSuggest().catch((err) => showError(err.message));
  }));
}

function betView(r) {
  const edge = r.lstm != null && r.p_market != null ? r.lstm - r.p_market : null;
  const call = r.lstm == null ? null : r.lstm > 0.5 ? "over" : "under";
  const settled = r.result === "over" || r.result === "under";
  return { ...r, edge, call, hit: settled && call ? call === r.result : null };
}

function renderBetsTable() {
  const f = S.betsFilter;
  let rows = S.bets.rows.map(betView);
  if (f.q) rows = rows.filter((r) => r.name.toLowerCase().includes(f.q.toLowerCase()));
  if (f.game) rows = rows.filter((r) => r.game_id === f.game);
  if (f.status === "pending") rows = rows.filter((r) => r.result === "pending");
  if (f.status === "settled") rows = rows.filter((r) => r.result !== "pending");
  const key = f.sort;
  rows.sort((a, b) => {
    let x = a[key], y = b[key];
    if (key === "edge") { x = x == null ? -1 : Math.abs(x); y = y == null ? -1 : Math.abs(y); }
    if (x == null) return 1; if (y == null) return -1;
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * f.dir;
  });
  $$("#bets-table th").forEach((th) => {
    if (th.dataset.sort === key) th.setAttribute("aria-sort", f.dir > 0 ? "ascending" : "descending"); else th.removeAttribute("aria-sort");
  });
  const icon = (hit) => hit
    ? `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m3 8.5 3 3 7-7"/></svg>`
    : `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4 4 8 8M12 4l-8 8"/></svg>`;
  $("#bets-table tbody").innerHTML = rows.map((r) => {
    const rad = r.edge == null ? 0 : 2 + Math.min(Math.abs(r.edge), 0.25) / 0.25 * 7;
    const res = r.result === "pending" ? `<span class="result pend">Pending</span>`
      : r.result === "push" ? `<span class="result pend">Push · ${r.pts}</span>`
      : `<span class="result ${r.hit ? "hit" : "miss"}">${icon(r.hit)}${r.result === "over" ? "Over" : "Under"} · ${r.pts}</span>`;
    return `<tr class="click" data-player="${r.player_id}" data-game="${esc(r.game_id)}" data-line="${r.line}" tabindex="0" title="Open in Predict">
      <td class="name"><span class="who">${face(r.player_id, r.name)}${esc(r.name)}</span></td>
      <td class="sub">${esc(r.matchup || r.game_id)}</td>
      <td class="num">${r.line.toFixed(1)}</td>
      <td class="num mk">${pct(r.p_market)}</td>
      <td class="num ir">${r.lstm == null ? `<span title="${esc(r.error)}">–</span>` : pct(r.lstm)}</td>
      <td class="num">${pct(r.baseline)}</td>
      <td>${r.call ? (r.call === "over" ? "Over" : "Under") : "–"}</td>
      <td class="num">${r.edge == null ? "–" : `<span class="edge${r.edge < 0 ? " neg" : ""}">${r.edge > 0 ? "+" : ""}${(r.edge * 100).toFixed(1)} pp<i style="width:${rad * 2}px;height:${rad * 2}px"></i></span>`}</td>
      <td>${res}</td></tr>`;
  }).join("");
  $("#bets-count").textContent = `${rows.length} of ${S.bets.rows.length}`;
  const empty = $("#bets-empty");
  empty.hidden = rows.length > 0;
  if (!rows.length) {
    empty.innerHTML = f.status === "settled"
      ? `<b>No settled lines yet</b>Lines settle once their games are in the box scores. Run <code>python setup_data.py</code>, then <code>python match_lines.py</code>.`
      : `<b>No lines match these filters</b>Clear the search or pick another game.`;
  }
}

function wireBets() {
  $("#bets-q").addEventListener("input", (e) => { S.betsFilter.q = e.target.value.trim(); renderBetsTable(); });
  $("#bets-game").addEventListener("change", (e) => { S.betsFilter.game = e.target.value; renderBetsTable(); });
  $$(".seg button").forEach((b) => b.addEventListener("click", () => {
    $$(".seg button").forEach((x) => x.setAttribute("aria-checked", x === b));
    S.betsFilter.status = b.dataset.status; renderBetsTable();
  }));
  $$("#bets-table th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    const f = S.betsFilter;
    if (f.sort === th.dataset.sort) f.dir *= -1; else { f.sort = th.dataset.sort; f.dir = ["name", "matchup", "call", "result"].includes(f.sort) ? 1 : -1; }
    renderBetsTable();
  }));
  const open = (tr) => { location.hash = `#predict?player=${tr.dataset.player}&game=${tr.dataset.game}&line=${tr.dataset.line}`; };
  $("#bets-table tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-player]"); if (tr) open(tr); });
  $("#bets-table tbody").addEventListener("keydown", (e) => { const tr = e.target.closest("tr[data-player]"); if (tr && e.key === "Enter") open(tr); });
}

// Runs
async function showRuns() {
  if (!S.runs) S.runs = await api("runs");
  const sel = $("#run-select");
  if (!sel.options.length) {
    if (!S.runs.length) { $("#metrics-table").innerHTML = `<tbody><tr><td class="sub">No run folders yet. Run <code>python run_pipeline.py</code>.</td></tr></tbody>`; return; }
    sel.innerHTML = S.runs.map((r) => `<option value="${esc(r.name)}">${esc(r.name)}</option>`).join("");
    const lstm = S.runs.find((r) => r.kind === "lstm");
    sel.value = (lstm || S.runs[0]).name;
  }
  renderRun();
  if (!S.calib) {
    $("#calib").innerHTML = `<div class="skel" style="height:260px"></div>`;
    $("#sigma").innerHTML = `<div class="skel" style="height:260px"></div>`;
    const [c, s] = await Promise.all([api("calibration"), api("sigma")]);
    S.calib = c; S.sigma = s;
  }
  renderCalib(); renderSigma();
}

function renderRun() {
  const run = S.runs.find((r) => r.name === $("#run-select").value);
  const m = run.metrics, prm = run.params;
  $("#metrics-proof").textContent = m ? `runs/${run.name}/metrics.json` : "";
  $("#metrics-proof").href = m ? `/files/runs/${run.name}/metrics.json` : "#";
  if (m && m.val) {
    const models = Object.keys(m.val);
    const cols = [["nll", "NLL", -1, 3], ["ece", "ECE", -1, 3], ["mae", "MAE (pts)", -1, 2], ["hit_rate", "Hit rate (proxy)", 1, 1]];
    const best = Object.fromEntries(cols.map(([k, , d]) => [k, models.reduce((a, b) => ((m.val[b][k] - m.val[a][k]) * d > 0 ? b : a))]));
    $("#metrics-table").innerHTML = `<thead><tr><th>Model</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join("")}</tr></thead><tbody>` +
      models.map((name) => `<tr><td class="name ${name === "LSTM" ? "ir" : ""}">${esc(name)}</td>${cols.map(([k, , , d]) => {
        const v = m.val[name][k];
        return `<td class="num${best[k] === name && models.length > 1 ? " best" : ""}">${k === "hit_rate" ? pct(v, d) : fx(v, d)}</td>`;
      }).join("")}</tr>`).join("") + `</tbody>`;
  } else $("#metrics-table").innerHTML = `<tbody><tr><td class="sub">This run has no metrics.json (it may have crashed).</td></tr></tbody>`;

  // scorer tiers
  if (m && m.val_by_tier) {
    const tiers = Object.entries(m.val_by_tier);
    const models = Object.keys(tiers[0][1]).filter((k) => k !== "rows");
    const short = (n) => (n === "linear regression" ? "Base" : n);
    const metricCols = ["nll", "ece"].flatMap((k) => models.map((n) => [k, n]));
    $("#tier-table").innerHTML = `<thead><tr><th>Tier</th><th class="num">Rows</th>${metricCols.map(([k, n]) => `<th class="num">${k.toUpperCase()} ${esc(short(n))}</th>`).join("")}</tr></thead><tbody>` +
      tiers.map(([t, v]) => {
        const best = { nll: models.reduce((a, b) => (v[b].nll < v[a].nll ? b : a)), ece: models.reduce((a, b) => (v[b].ece < v[a].ece ? b : a)) };
        return `<tr><td>${esc(t.replace(" scorers", ""))}</td><td class="num">${v.rows.toLocaleString()}</td>${metricCols.map(([k, n]) => `<td class="num${best[k] === n ? " best" : ""}">${fx(v[n][k], 3)}</td>`).join("")}</tr>`;
      }).join("") + `</tbody>`;
  } else $("#tier-table").innerHTML = `<tbody><tr><td class="sub">Tier breakdown is written by lstm.py runs only.</td></tr></tbody>`;

  // learning curve
  $("#curve-proof").textContent = run.learning_curve ? "learning_curve.png" : "";
  $("#curve-proof").href = run.learning_curve ? `/files/${run.learning_curve}` : "#";
  const baseNll = m && m.val && m.val["linear regression"] ? m.val["linear regression"].nll : null;
  $("#curve").innerHTML = run.history ? curveSVG($("#curve"), run.history, m ? m.best_epoch : null, baseNll)
    : `<p class="sub">No history.csv in this run. Baseline runs fit in one step, so there is no curve.</p>`;

  // record
  const p = prm || {};
  const rec = [
    ["Run", run.name], ["Script", p.script], ["Git commit", p.git_commit], ["Started", p.started],
    ["Seed", p.params && p.params.seed], ["Data fraction", p.params && p.params.frac],
    ["Train / val rows", m ? `${(m.train_rows || 0).toLocaleString()} / ${(m.val_rows || 0).toLocaleString()}` : "–"],
    ["Parameters", m && m.parameters ? m.parameters.toLocaleString() : "–"],
    ["Best epoch", m && m.best_epoch ? `${m.best_epoch} of ${m.epochs_run}` : "–"],
    ["Split", p.params && p.params.split ? `train ${p.params.split.train}, val ${p.params.split.val}` : "–"],
    ["Python / torch", p.versions ? `${p.versions.python} / ${p.versions.torch || "–"}` : "–"],
    ["Command", p.command],
  ];
  $("#params").innerHTML = rec.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v ?? "–")}</dd></div>`).join("");
}

// Charts are drawn at the container's real width, so 12px text stays 12px on a phone
// and on a projector. Series names sit in an HTML legend under the plot.
function chartWidth(el) { return Math.max(300, Math.round(el.clientWidth || 600)); }
function frame(W, H, pad, xs, ys, xt, yt, xl, yl) {
  const [x0, x1] = xs, [y0, y1] = ys;
  const X = (v) => pad.l + ((v - x0) / (x1 - x0)) * (W - pad.l - pad.r);
  const Y = (v) => H - pad.b - ((v - y0) / (y1 - y0)) * (H - pad.t - pad.b);
  let g = "";
  yt.forEach((v) => { g += `<line class="grid" x1="${pad.l}" x2="${W - pad.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yl(v)}</text>`; });
  xt.forEach((v) => { g += `<text x="${X(v)}" y="${H - pad.b + 18}" text-anchor="middle">${xl(v)}</text>`; });
  g += `<line class="axis" x1="${pad.l}" x2="${W - pad.r}" y1="${H - pad.b}" y2="${H - pad.b}"/>`;
  return { X, Y, g };
}
const path = (pts) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
const ticks = (lo, hi, n = 4) => { const s = (hi - lo) / n; return Array.from({ length: n + 1 }, (_, i) => lo + i * s); };
const legend = (items) => `<div class="chart-legend">${items.map(([k, t]) => `<span><i class="${k}"></i>${t}</span>`).join("")}</div>`;
const axisNote = (t) => `<p class="hint" style="margin-top:6px">${t}</p>`;

function curveSVG(el, hist, best, baseNll) {
  const W = chartWidth(el), H = 260, pad = { t: 12, r: 12, b: 30, l: 50 };
  const vals = hist.flatMap((h) => [h.train_nll, h.val_nll]).concat(baseNll ?? []);
  let lo = Math.min(...vals), hi = Math.max(...vals); const m = (hi - lo) * 0.12 || 0.01; lo -= m; hi += m;
  const ep = hist.map((h) => h.epoch);
  const f = frame(W, H, pad, [ep[0], ep[ep.length - 1]], [lo, hi], ep, ticks(lo, hi), (v) => v, (v) => v.toFixed(3));
  const tr = hist.map((h) => [f.X(h.epoch), f.Y(h.train_nll)]), va = hist.map((h) => [f.X(h.epoch), f.Y(h.val_nll)]);
  let s = f.g;
  if (best) s += `<line class="best-epoch" x1="${f.X(best)}" x2="${f.X(best)}" y1="${pad.t}" y2="${H - pad.b}"/>`;
  if (baseNll != null) s += `<line class="s-dash" x1="${pad.l}" x2="${W - pad.r}" y1="${f.Y(baseNll)}" y2="${f.Y(baseNll)}"/>`;
  s += `<path class="s-alt" d="${path(tr)}"/><path class="s-ir" d="${path(va)}"/>`;
  s += va.map(([x, y]) => `<circle class="d-ir" cx="${x}" cy="${y}" r="3.5"/>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Learning curve: train and validation NLL per epoch">${s}</svg>` +
    legend([["k-ir", `LSTM val ${VAL}`], ["k-alt", "LSTM train"], ...(baseNll != null ? [["k-base", `baseline val <b>${baseNll.toFixed(3)}</b>`]] : []), ...(best ? [["k-best", `best epoch <b>${best}</b>`]] : [])]) +
    axisNote("Epoch on x · Gaussian NLL in points, lower is better.");
}

function renderCalib() {
  const c = S.calib, el = $("#calib");
  $("#calib-sub").textContent = `live · ${c.rows.toLocaleString()} val rows · proxy line`;
  const W = chartWidth(el), H = Math.min(320, Math.max(240, W * 0.55)), pad = { t: 12, r: 12, b: 30, l: 46 };
  const f = frame(W, H, pad, [0, 1], [0, 1], [0, .25, .5, .75, 1], [0, .25, .5, .75, 1], (v) => `${v * 100}%`, (v) => `${v * 100}%`);
  let s = f.g + `<line class="s-diag" x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(1)}" y2="${f.Y(1)}"/>`;
  const maxN = Math.max(...Object.values(c.models).flatMap((m) => m.bins.map((b) => b.n)));
  const draw = (key, cls, dot) => {
    const m = c.models[key]; if (!m) return;
    const pts = m.bins.filter((b) => b.n).map((b) => [f.X(b.stated), f.Y(b.observed), b.n]);
    s += `<path class="${cls}" d="${path(pts)}"/>` + pts.map(([x, y, n]) => `<circle class="${dot}" cx="${x}" cy="${y}" r="${2.5 + 5 * Math.sqrt(n / maxN)}"><title>${n.toLocaleString()} games</title></circle>`).join("");
  };
  draw("baseline", "s-base", "d-base");
  draw("lstm", "s-ir", "d-ir");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reliability diagram for both models">${s}</svg>` +
    legend([["k-ir", `LSTM · ECE <b>${c.models.lstm.ece.toFixed(3)}</b>`], ["k-base-solid", `Baseline · ECE <b>${c.models.baseline.ece.toFixed(3)}</b>`], ["k-diag", "perfect calibration"]]) +
    axisNote("Stated P(over) on x, how often it actually went over on y. Dot size = number of games.");
}

function renderSigma() {
  const d = S.sigma, el = $("#sigma");
  $("#sigma-sub").textContent = `live · val ${d.season}`;
  const W = chartWidth(el), H = 260, pad = { t: 12, r: 12, b: 30, l: 40 };
  const n = d.rows.length;
  const hi = Math.ceil(Math.max(d.baseline_sigma, ...d.rows.flatMap((r) => [r.lstm_sigma, r.actual_spread])) + 1);
  const narrow = W < 460;
  const f = frame(W, H, pad, [-0.5, n - 0.5], [0, hi], d.rows.map((_, i) => i).filter((i) => !narrow || i % 2 === 0), ticks(0, hi, 4), (i) => {
    const r = d.rows[i]; return r.hi == null ? `${r.lo}+` : `${r.lo}–${r.hi}`;
  }, (v) => v.toFixed(0));
  let s = f.g;
  const L = d.rows.map((r, i) => [f.X(i), f.Y(r.lstm_sigma)]), A = d.rows.map((r, i) => [f.X(i), f.Y(r.actual_spread)]);
  s += `<line class="s-dash" x1="${pad.l}" x2="${W - pad.r}" y1="${f.Y(d.baseline_sigma)}" y2="${f.Y(d.baseline_sigma)}"/>`;
  s += `<path class="s-alt" d="${path(A)}"/>` + A.map(([x, y]) => `<circle class="d-alt" cx="${x}" cy="${y}" r="3"/>`).join("");
  s += `<path class="s-ir" d="${path(L)}"/>` + L.map(([x, y], i) => `<circle class="d-ir" cx="${x}" cy="${y}" r="4"><title>${d.rows[i].n.toLocaleString()} games</title></circle>`).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted sigma by scoring level">${s}</svg>` +
    legend([["k-ir", "LSTM median σ"], ["k-alt", "actual spread of misses"], ["k-base", `baseline fixed σ <b>${d.baseline_sigma.toFixed(2)}</b>`]]) +
    axisNote("Player's 10-game scoring average on x · σ in points on y.");
}

// Pipeline
async function showPipeline() {
  await loadStatus();
  const st = S.status;
  $("#line-map").innerHTML = st.steps.map((s) => `<li class="station ${s.state}">
      <div class="dot" aria-hidden="true"></div>
      <h3>${esc(s.name)}</h3>
      <p>${s.script ? `<code>${esc(s.script)}</code> · ` : ""}${esc(s.detail)}</p>
      ${s.file ? `<p>updated ${esc(s.file.modified.replace("T", " "))}</p>` : ""}
      <span class="chip ${s.state === "built" ? "chip-win" : s.state === "missing" ? "chip-warn" : ""}">${s.state}</span>
    </li>`).join("");
  $("#eda-summary").textContent = st.eda_summary || "No figures/eda_summary.txt yet. Run python eda.py.";
  const nice = (n) => n.replace(/^eda_\d+_/, "").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  $("#gallery").innerHTML = st.figures.map((f) => `<figure><a href="/files/${esc(f.file)}" target="_blank"><img src="/files/${esc(f.file)}" alt="${esc(nice(f.name))}" loading="lazy"></a><figcaption>${esc(nice(f.name))}</figcaption></figure>`).join("")
    || `<p class="sub">No EDA plots yet.</p>`;
}

// Experimental
async function showExperimental() {
  if (!S.exp) S.exp = await api("experimental");
  const x = S.exp, sg = x.sigma;
  $("#exp-sub").textContent = `σ factor ${fx(sg.scale, 3)} fitted on ${sg.n_val.toLocaleString()} ${sg.season} rows (val NLL ${fx(sg.nll_before, 4)} → ${fx(sg.nll_after, 4)})`;
  if (!x.summary.length) {
    $("#exp-summary").innerHTML = `<tbody><tr><td class="sub">No settled lines yet.</td></tr></tbody>`;
    $("#exp-weights").innerHTML = ""; $("#exp-rows").innerHTML = ""; return;
  }
  const lls = x.summary.map((r) => r.log_loss).filter((v) => v != null), bestLL = Math.min(...lls);
  $("#exp-summary").innerHTML = `<thead><tr><th>Variant</th><th>How</th><th class="num">Picks</th><th class="num">Record</th><th class="num">Hit rate</th><th class="num">Log loss</th></tr></thead><tbody>` +
    x.summary.map((r) => `<tr><td class="name">${esc(r.label)}</td><td class="sub">${esc(r.note)}</td>
      <td class="num">${r.picks}${r.picks < r.of ? `<small class="sub"> of ${r.of}</small>` : ""}</td>
      <td class="num">${r.wins}–${r.picks - r.wins}</td><td class="num">${pct(r.hit)}</td>
      <td class="num">${r.log_loss == null ? "–" : r.log_loss === bestLL ? `<b>${fx(r.log_loss, 4)}</b>` : fx(r.log_loss, 4)}</td></tr>`).join("") + "</tbody>";
  $("#exp-weights").innerHTML = `<thead><tr><th>Game day</th><th class="num">Blend weight on LSTM</th><th class="num">σ factor</th><th>Fitted on</th></tr></thead><tbody>` +
    x.weights.map((w) => `<tr><td>${esc(w.day)}</td><td class="num">${fx(w.w, 2)}</td><td class="num">${fx(w.s, 2)}</td>
      <td class="sub">${w.default ? `defaults (fewer than ${x.settings.min_prior} earlier lines)` : `${w.fitted_on} earlier lines`}</td></tr>`).join("") + "</tbody>";
  const cell = (p, r) => {
    if (p == null) return `<td class="num sub">–</td>`;
    const settled = r.result === "over" || r.result === "under";
    const ok = settled ? (p > 0.5) === (r.result === "over") : null;
    return `<td class="num${ok === true ? " ok" : ok === false ? " bad" : ""}">${pct(p)}</td>`;
  };
  const rows = [...x.rows].sort((a, b) => (b.tipoff_utc || "").localeCompare(a.tipoff_utc || "") || a.name.localeCompare(b.name));
  $("#exp-rows").innerHTML = `<thead><tr><th>Player</th><th>Day</th><th class="num">Line</th><th class="num">Market</th><th class="num">LSTM</th><th class="num">Cal. σ</th><th class="num">σ on lines</th><th class="num">Blend</th><th class="num">Small edge</th><th>Result</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td class="name"><span class="who">${face(r.player_id, r.name)}${esc(r.name)}</span></td><td class="sub">${esc(r.day)}</td><td class="num">${fx(r.line, 1)}</td>
      ${cell(r.p_market, r)}${cell(r.lstm, r)}${cell(r.lstm_cal, r)}${cell(r.lstm_lines, r)}${cell(r.blend, r)}${cell(r.small_edge, r)}
      <td>${r.result === "pending" ? `<span class="result pend">Pending</span>` : r.result === "push" ? `<span class="result pend">Push · ${r.pts}</span>` : `${r.result === "over" ? "Over" : "Under"} · ${r.pts}`}</td></tr>`).join("") + "</tbody>";
  $("#exp-count").textContent = `${rows.length} lines · green = right side, red = wrong side`;
}

// Boot
async function boot() {
  wirePredict(); wireBets(); wireSuggest();
  $("#run-select").addEventListener("change", renderRun);
  window.addEventListener("hashchange", route);
  let rz;
  window.addEventListener("resize", () => {            // charts are drawn at real width
    clearTimeout(rz);
    rz = setTimeout(() => {
      if (!$("#view-runs").hidden && S.runs) { renderRun(); if (S.calib) { renderCalib(); renderSigma(); } }
      if (!$("#view-predict").hidden && S.pred) renderRecent();
    }, 150);
  });
  try { await loadStatus(); } catch (e) { showError(e.message); }
  if (!location.hash) history.replaceState(null, "", "#predict");
  setLoading(true);
  await route();
  setLoading(false);
}
boot();
