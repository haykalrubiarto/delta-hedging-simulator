{
const $ = id => document.getElementById(id);
const PATHS = 20000;

// `say` is how a rule reads inside the sentence; policy numbers follow `enum Policy` in cpp/params.hpp.
const RULES = [
  { id: "optimal", name: "Optimal", say: "the best possible hedge", policy: 5 },
  { id: "corrected", name: "Corrected band", say: "the corrected band", policy: 7 },
  { id: "ww", name: "Whalley–Wilmott band", say: "the Whalley–Wilmott band", policy: 4 },
  { id: "band", name: "Fixed ±0.05 band", say: "a fixed ±0.05 band", policy: 3, width: 0.05 },
  { id: "leland", name: "Leland, every look", say: "Leland’s delta at every look", policy: 2 },
  { id: "delta", name: "Delta, every look", say: "delta at every look", policy: 1 },
  { id: "weekly", name: "Delta, once a week", say: "delta once a week", policy: 1, weekly: true },
  { id: "none", name: "No hedge", say: "no hedge", policy: 0 },
];
const rule = id => RULES.find(r => r.id === id);

const defaults = { type: "call", K: 100, months: 3, vol: 20, bp: 20, gamma: 0, looks: "1", world: "same", ruleA: "optimal", ruleB: "delta" };
const state = { ...defaults };
let path = 11, step = null, whenFrac = 0.5;

const money = (v, d = 2) => (v < -0.5 * 10 ** -d ? "−$" : "$") + Math.abs(v).toFixed(d);
// A plain number with a real minus sign and no negative zero.
const num = (v, d = 2) => (v < -0.5 * 10 ** -d ? "−" : "") + Math.abs(v).toFixed(d);
// Colours a slider's track up to its thumb.
const fill = el => el.style.setProperty("--p", 100 * (el.value - el.min) / (el.max - el.min) + "%");
const cssRow = cells => `<tr>${cells.map(c => `<td>${c}</td>`).join("")}</tr>`;

function market() {
  const T = state.months / 12, s = state.vol / 100, steps = Math.round(252 * T) * +state.looks;
  const m = {
    S0: 100, K: state.K, T, r: 0.02, is_call: state.type.includes("call") ? 1 : 0,
    position: state.type.startsWith("long") ? 1 : -1, sigma_h: s, world: 0, mu: 0.02, sigma: s,
    lambda: state.bp / 1e4, gamma: 10 ** state.gamma, every: 1, width: 1, steps, paths: PATHS, seed: 2, threads: 1,
  };
  if (state.world === "high") m.sigma = 1.25 * s;
  if (state.world === "low") m.sigma = 0.75 * s;
  if (state.world === "heston") Object.assign(m, { world: 1, v0: s * s, theta: s * s, kappa: 3, xi: 2.5 * s, rho: -0.7 });
  // Jumps carry part of the variance, so total volatility still matches.
  if (state.world === "jumps") Object.assign(m, { world: 2, jump_rate: 2, jump_mean: -0.15 * s, jump_std: 0.35 * s, sigma: s * Math.sqrt(1 - 2 * (0.15 ** 2 + 0.35 ** 2)) });
  return m;
}
const args = r => ({ policy: r.policy, width: r.width ?? 1, every: r.weekly ? 5 * state.looks : 1 });

// ---- drawing ------------------------------------------------------------------
const line = (xs, ys) => xs.map((x, i) => `${i ? "L" : "M"}${x.toFixed(1)},${ys[i].toFixed(1)}`).join("");
const area = (xs, lo, hi) => line(xs, hi) + line([...xs].reverse(), [...lo].reverse()).replace("M", "L") + "Z";
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw));
  const s = [1, 2, 5, 10].map(k => k * p).find(k => k >= raw), out = [];
  for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9; v += s) out.push(Math.abs(v) < 1e-12 ? 0 : v);
  return out;
}
const scale = (a, b, p, q) => v => p + (v - a) / (b - a) * (q - p);
const hGrid = (ts, y, W, L, R, fmt) => ts.map(t => `<path d="M${L},${y(t)}H${W - R}" stroke="var(--rule)"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${fmt(t)}</text>`).join("");
const xTicks = (ts, x, yy, fmt) => ts.map(t => `<text x="${x(t)}" y="${yy}" text-anchor="middle">${fmt(t)}</text>`).join("");

// Puts an SVG in `el` and wires a hover read-out; `hover(px)` returns {x, html}.
function plot(el, H, svg, hover) {
  el.innerHTML = `<svg height="${H}" viewBox="0 0 ${el.clientWidth} ${H}">${svg}<path class="cross" stroke="var(--mute)" visibility="hidden"/></svg><div class="tip"></div>`;
  const s = el.firstChild, tip = el.lastChild, cross = s.querySelector(".cross");
  s.onpointermove = ev => {
    const h = hover(ev.clientX - s.getBoundingClientRect().left);
    if (!h) return s.onpointerleave();
    cross.setAttribute("d", `M${h.x},8V${H - 26}`), cross.setAttribute("visibility", "visible");
    tip.innerHTML = h.html, tip.style.display = "block";
    const w = tip.offsetWidth;
    tip.style.left = (h.x + w + 14 > el.clientWidth ? Math.max(0, h.x - w - 10) : h.x + 10) + "px";
  };
  s.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.style.display = "none"; };
}

let study = null, traces = null, mapData = null;
const names = () => [rule(state.ruleA).name, rule(state.ruleB).name];

// Running totals of cost and trades, rebuilt from the replayed positions.
function totals(t, m) {
  let cost = 0, n = 0, prev = 0;
  const costs = [], trades = [];
  for (let i = 0; i <= m.steps; ++i) {
    const D = Math.exp(-m.r * m.T * i / m.steps), dy = i < m.steps ? Math.abs(t.y[i] - prev) : Math.abs(prev);
    cost += D * m.lambda * t.S[i] * dy;
    if (dy > 0 && i < m.steps) n++;
    prev = t.y[i];
    costs.push(cost), trades.push(n);
  }
  return { costs, trades };
}

const LEFT = 40, RIGHT = 12;
// `step` can fall between two looks. drawPath draws the whole market once; movePath reveals it up to `step`.
let movePath = () => {};
function drawPath() {
  if (!traces) return;
  const { m, a, b, ta, tb } = traces, el = $("path"), W = el.clientWidth, H = el.clientHeight, L = LEFT, R = RIGHT;
  const n = m.steps, days = n / state.looks, split = Math.round(H * 0.66), now = () => Math.min(step ?? n, n);
  const x = scale(0, n, L, W - R), xs = Array.from({ length: n + 1 }, (_, i) => x(i));
  // Above: shares held.
  const all = [...a.y, ...b.y, ...a.lo, ...a.hi], y2 = scale(Math.min(...all) - 0.03, Math.max(...all) + 0.03, split, 28);
  let g = `<clipPath id="seen"><rect x="0" y="0" height="${H}"/></clipPath><text class="name" x="0" y="14">Shares held per option</text>` + hGrid(ticks(Math.min(...all), Math.max(...all), 4), y2, W, L, R, t => num(t, Number.isInteger(+t.toFixed(2)) ? 0 : 1 + !Number.isInteger(+(10 * t).toFixed(1))))
    + `<path clip-path="url(#seen)" d="${area(xs.slice(0, n), Array.from(a.lo.subarray(0, n), y2), Array.from(a.hi.subarray(0, n), y2))}" fill="var(--a)" opacity=".2"/>`
    + `<path class="held-b" fill="none" stroke="var(--b)" stroke-width="2.2"/><path class="held-a" fill="none" stroke="var(--a)" stroke-width="3.4"/>`;
  // Below: the stock, on the same days.
  const lo = Math.min(m.K, ...a.S), hi = Math.max(m.K, ...a.S), pad = 0.06 * (hi - lo), y1 = scale(lo - pad, hi + pad, H - 32, split + 56);
  g += `<text class="name" x="0" y="${split + 40}">Stock price</text>` + hGrid(ticks(lo - pad, hi + pad, 2), y1, W, L, R, t => "$" + t)
    + `<path d="M${L},${y1(m.K)}H${W - R}" stroke="var(--mute)" stroke-dasharray="2 4"/><text x="${W - R}" y="${y1(m.K) - 6}" text-anchor="end">strike</text>`
    + `<path clip-path="url(#seen)" d="${line(xs, Array.from(a.S.subarray(0, n + 1), y1))}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linejoin="round"/>`
    + `<circle class="now" r="4.5" fill="var(--ink)"/>`
    + xTicks(ticks(0, days, W < 500 ? 4 : 7).filter(t => Number.isInteger(t) && x(t * state.looks) < W - 20), t => x(t * state.looks), H - 8, t => t ? "day " + t : "start");
  plot(el, H, g, px => {
    const i = Math.max(0, Math.min(Math.floor(now()), Math.round((px - L) / (W - R - L) * n)));
    return { x: x(i), html: `Day ${(i / state.looks).toFixed(state.looks > 1 ? 1 : 0)}, stock ${money(a.S[i])}<br>${names()[0]}: ${num(a.y[i], 3)} shares<br>${names()[1]}: ${num(b.y[i], 3)} shares` };
  });
  const rect = el.querySelector("#seen rect"), dot = el.querySelector(".now"), day = $("day");
  const held = [[".held-a", a], [".held-b", b]].map(([c, t]) => {
    const ys = Array.from(t.y.subarray(0, n + 1), y2);
    return { node: el.querySelector(c), ys, steps: ys.map((y, i) => i ? `H${xs[i].toFixed(1)}V${y.toFixed(1)}` : `M${xs[0].toFixed(1)},${y.toFixed(1)}`) };
  });
  const note = (t, tt, k) => `${tt.trades[k]} trades, ${money(tt.costs[k])} in costs<br>P&amp;L ${money(t.pnl[k])}`;
  let shown = -1;
  day.max = n;
  movePath = () => {
    const t = now(), k = Math.floor(t), f = t - k, px = x(t);
    rect.setAttribute("width", t < n ? px : W);
    dot.setAttribute("cx", px), dot.setAttribute("cy", y1(f ? a.S[k] + f * (a.S[k + 1] - a.S[k]) : a.S[k]));
    // A trade slides to its new level over the first part of the day.
    const e = f ? 1 - (1 - Math.min(1, f / 0.6)) ** 3 : 1;
    for (const { node, ys, steps } of held) {
      const from = ys[Math.max(0, k - 1)];
      node.setAttribute("d", (k ? steps.slice(0, k).join("") + `H${xs[k].toFixed(1)}` : `M${xs[0].toFixed(1)},${from.toFixed(1)}`) + `V${(from + e * (ys[k] - from)).toFixed(2)}H${px.toFixed(2)}`);
    }
    day.value = t, fill(day);
    if (k === shown) return;
    shown = k;
    $("dayout").textContent = `${Math.round(k / state.looks)} of ${days}`;
    $("noteA").innerHTML = note(a, ta, k), $("noteB").innerHTML = note(b, tb, k);
  };
  movePath();
}

function drawDist() {
  if (!study) return;
  const A = study.by[state.ruleA], B = study.by[state.ruleB], el = $("dist"), W = el.clientWidth, L = 12, R = 12, H = 320;
  const sorted = [A, B].map(r => r.sorted ??= r.pnl.slice().sort());
  const q = p => sorted.map(s => s[Math.floor(p * (PATHS - 1))]);
  const lo = Math.min(...q(0.004)), hi = Math.max(...q(0.998)), N = W < 500 ? 36 : 60, w = (hi - lo) / N;
  const bins = [A, B].map(r => {
    const h = new Float64Array(N);
    for (const v of r.pnl) { const i = Math.floor((v - lo) / w); if (i >= 0 && i < N) h[i] += 100 / PATHS; }
    return h;
  });
  const x = scale(lo, hi, L, W - R), y = scale(0, Math.max(...bins[0], ...bins[1]) * 1.06, H - 30, 10);
  const shape = h => { let d = `M${x(lo)},${y(0)}`; h.forEach((v, i) => d += `V${y(v).toFixed(1)}H${x(lo + (i + 1) * w).toFixed(1)}`); return d + `V${y(0)}`; };
  const colour = ["var(--a)", "var(--b)"];
  const g = [1, 0].map(i => `<path d="${shape(bins[i])}Z" fill="${colour[i]}" opacity=".14"/><path d="${shape(bins[i])}" fill="none" stroke="${colour[i]}" stroke-width="2.4"/>`).join("")
    + (lo < 0 && hi > 0 ? `<path d="M${x(0)},10V${H - 30}" stroke="var(--ink)" stroke-dasharray="2 4"/><text x="${x(0) + 7}" y="20">break even</text>` : "")
    + `<path d="M${L},${H - 30}H${W - R}" stroke="var(--ink)"/>` + xTicks(ticks(lo, hi, W < 500 ? 4 : 8).filter(t => x(t) > 26 && x(t) < W - 26), x, H - 10, t => money(t, hi - lo < 6 ? 2 : 0));
  plot(el, H, g, px => {
    const i = Math.floor((px - L) / (W - L - R) * N);
    if (i < 0 || i >= N) return null;
    return { x: x(lo + (i + 0.5) * w), html: `P&amp;L ${money(lo + i * w)} to ${money(lo + (i + 1) * w)}<br>${names()[0]}: ${bins[0][i].toFixed(1)}% of markets<br>${names()[1]}: ${bins[1][i].toFixed(1)}% of markets` };
  });
  const row = (label, f) => cssRow([label, f(B), f(A)]);
  $("stats").innerHTML = row("Mean P&amp;L", r => money(r.mean)) + row("Std deviation", r => money(r.std))
    + row("Mean loss, worst 5%", r => money(r.cvar95)) + row("Costs paid", r => money(r.cost)) + row("Trades", r => r.trades.toFixed(0));
  const d = B.cvar95 - A.cvar95, say = k => `<span class="rule-${k}">${rule(state[k === "a" ? "ruleA" : "ruleB"]).say}</span>`;
  $("distTitle").innerHTML = state.ruleA === state.ruleB ? "Pick two different hedges above to compare their outcomes."
    : `In the worst 5% of markets, ${say("b")} loses ${Math.abs(d) < 0.005 ? "about as much as" : `<mark>${money(Math.abs(d))} ${d > 0 ? "more" : "less"}</mark> than`} ${say("a")}.`;
}

// The result, inside the sentence.
function drawAnswer() {
  if (!study) return;
  const matched = state.world === "same", key = matched ? "ce" : "cvar95";
  const d = study.by[state.ruleB][key] - study.by[state.ruleA][key], same = Math.abs(d) < 0.005;
  $("verb").textContent = matched ? "costs me" : "loses me";
  $("answer").textContent = same ? "about the same" : `${money(Math.abs(d))} ${d > 0 ? "more" : "less"}`;
  $("than").textContent = same ? "as" : "than";
  $("tail").textContent = matched ? "." : " in the worst 5% of markets.";
  $("risk").textContent = matched ? "The cost is adjusted for my risk aversion, which is" : "My risk aversion is";
}

function drawLeague() {
  if (!study) return;
  // The control problem assumes the market behaves as believed. When it does not,
  // exponential utility is dominated by a few paths, so score on tail loss instead.
  const matched = state.world === "same", key = matched ? "ce" : "cvar95";
  $("metric").textContent = matched ? "Risk-adjusted cost" : "Mean loss, worst 5%";
  $("leagueNote").textContent = matched
    ? "Risk-adjusted cost is what you would pay, on top of the Black–Scholes price, to be rid of the hedging problem. No rule can beat the optimum beyond simulation noise."
    : "The market no longer behaves the way every rule assumes, so nothing here is guaranteed to be best. Rules are ranked by their average loss in the worst 5% of markets.";
  const rows = RULES.map(r => ({ r, s: study.by[r.id] })).sort((p, q) => p.s[key] - q.s[key]);
  const best = rows[0].s[key], cap = 2.6 * Math.abs(rows[Math.min(3, rows.length - 1)].s[key]);
  $("league").innerHTML = rows.map(({ r, s }) => {
    const c = r.id === state.ruleA ? "var(--a)" : r.id === state.ruleB ? "var(--b)" : "var(--bar)";
    const w = Math.max(0, Math.min(100, 100 * s[key] / cap));
    return `<tr style="--c:${c}"${c === "var(--bar)" ? "" : ' class="picked"'}>` + [r.name, `<i style="width:${w}%"${s[key] > cap ? ' class="cut"' : ""}></i>`, money(s[key]), money(s[key] - best), money(s.cost), s.trades.toFixed(0)].map(v => `<td>${v}</td>`).join("") + "</tr>";
  }).join("");
  $("timing").innerHTML = `Solved the optimal hedge in ${study.solver.ms.toFixed(0)} ms and simulated ${(RULES.length * PATHS).toLocaleString("en")} hedged options in ${study.simMs.toFixed(0)} ms on this device. <span class="bars">A broken bar is too long to draw.</span>`;
}

function drawMap() {
  if (!mapData) return;
  const { S, bands: [opt, cor, ww], m } = mapData, el = $("map"), W = el.clientWidth, H = el.clientHeight, L = 46, R = 12;
  const lo = Math.min(...opt.lo, ...ww.lo, ...cor.lo), hi = Math.max(...opt.hi, ...ww.hi, ...cor.hi);
  const x = scale(S[0], S[S.length - 1], L, W - R), y = scale(lo - 0.02, hi + 0.02, H - 48, 26), xs = Array.from(S, x);
  const ln = (v, c, w) => `<path d="${line(xs, Array.from(v, y))}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
  // Holdings climb to the right for sold options and fall for bought ones; label the empty corners.
  const climbs = opt.hi[S.length - 1] > opt.hi[0], [near, far] = [L + 14, W - R - 14];
  const say = (x, y, end, rows) => rows.map((t, i) => `<text class="say" x="${x}" y="${y + 18 * i}" text-anchor="${end ? "end" : "start"}">${t}</text>`).join("");
  const advice = say(climbs ? near : far, 62, !climbs, ["Too many shares?", W < 500 ? "Sell." : "Sell down to the band."]) + say(climbs ? far : near, H - 92, climbs, ["Too few?", W < 500 ? "Buy." : "Buy up to the band."]);
  // Name each band on the open right-hand side, level with a dot on it. A phone has no room, so it relies on the key.
  const outer = b => climbs ? b.lo : b.hi;
  const tag = (v, c, name, at) => {
    const level = lo + at * (hi - lo), cross = v => xs[Array.from(v).findIndex(q => climbs ? q >= level : q <= level)];
    const px = cross(v), py = y(level), end = Math.max(cross(outer(ww)), cross(outer(cor)), cross(outer(opt))) + 30;
    const under = xs.some((q, i) => q > end && q < end + 220 && y(opt.hi[i]) < py + 14 && y(opt.lo[i]) > py - 14);
    if (W < 500 || !(end + 220 < W) || under) return "";
    return `<path d="M${px},${py}H${end}" stroke="${c}" stroke-width="1.5"/><circle cx="${px}" cy="${py}" r="5" fill="${c}" stroke="var(--deep)" stroke-width="2"/><text class="say" x="${end + 8}" y="${py + 5}" style="fill:${c}">${name}</text>`;
  };
  const tags = tag(outer(ww), "var(--ww)", "Whalley–Wilmott formula", 0.62)
    + tag(outer(cor), "var(--corrected)", "Corrected formula", 0.45) + tag(opt.lo.map((v, i) => (v + opt.hi[i]) / 2), "var(--optimal-text)", "Optimal: do nothing in here", 0.28);
  const g = `<text class="name" x="0" y="14">Shares held per option</text>` + hGrid(ticks(lo, hi, 5), y, W, L, R, t => num(t, Number.isInteger(+t.toFixed(2)) ? 0 : 1 + !Number.isInteger(+(10 * t).toFixed(1))))
    + `<path d="${area(xs, Array.from(opt.lo, y), Array.from(opt.hi, y))}" fill="var(--optimal)" stroke="var(--optimal)" stroke-width="2"/>`
    + ln(ww.lo, "var(--ww)", 2.5) + ln(ww.hi, "var(--ww)", 2.5) + ln(cor.lo, "var(--corrected)", 2.5) + ln(cor.hi, "var(--corrected)", 2.5) + tags
    + xTicks(ticks(S[0], S[S.length - 1], W < 500 ? 4 : 8).filter(t => x(t) > L + 10 && x(t) < W - 26), x, H - 28, t => "$" + t)
    + `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Stock price (strike $${m.K})</text>` + advice;
  plot(el, H, g, px => {
    const i = Math.max(0, Math.min(S.length - 1, Math.round((px - L) / (W - R - L) * (S.length - 1))));
    const f = b => `${num(b.lo[i], 3)} to ${num(b.hi[i], 3)}`;
    return { x: xs[i], html: `Stock ${money(S[i])}<br>Optimal: ${f(opt)}<br>Corrected: ${f(cor)}<br>Whalley–Wilmott: ${f(ww)}` };
  });
}
const drawAll = () => { fitWords(); drawPath(); drawDist(); drawAnswer(); drawLeague(); drawMap(); };

// ---- talking to the engine ------------------------------------------------------
const run = startEngine();
let version = 0;
const fail = err => { $("error").hidden = false; $("error").textContent = `The simulation could not run: ${err.message}`; };

async function loadTraces(m = market()) {
  const v = version, p = path, ra = state.ruleA, rb = state.ruleB;
  const [a, b] = await run("replay", { market: m, rules: [args(rule(ra)), args(rule(rb))], path: p });
  if (v !== version || p !== path || ra !== state.ruleA || rb !== state.ruleB) return;
  traces = { m, a, b, ta: totals(a, m), tb: totals(b, m) };
  drawPath();
}

let mapBusy = false, mapAgain = false;
async function loadMap() {
  if (mapBusy) { mapAgain = true; return; }
  mapBusy = true;
  const m = market(), i = Math.min(m.steps - 1, Math.round(whenFrac * m.steps));
  const w = 2.2 * m.sigma_h * Math.sqrt(m.T), S = Float64Array.from({ length: 161 }, (_, j) => m.K * Math.exp(w * (j / 80 - 1)));
  $("when").max = m.steps - 1, $("when").value = i, fill($("when"));
  $("whenout").textContent = `${Math.floor(i / state.looks)} of ${m.steps / state.looks}`;
  try {
    const bands = await run("bands", { market: m, rules: ["optimal", "corrected", "ww"].map(id => args(rule(id))), step: i, S });
    mapData = { S, bands, m };
    drawMap();
  } finally { mapBusy = false; }
  if (mapAgain) { mapAgain = false; await loadMap(); }
}

let studying = false, studyAgain = false;
async function refresh() {
  ++version;
  step = null, stop();
  document.body.classList.add("busy");
  if (studying) { studyAgain = true; return; }  // only the newest settings run next
  studying = true, studyAgain = false;
  const m = market();
  let r;
  try { r = await run("study", { market: m, rules: RULES.map(args) }); } finally { studying = false; }
  if (studyAgain) return refresh();
  study = { ...r, by: Object.fromEntries(RULES.map((q, i) => [q.id, r.results[i]])) };
  $("error").hidden = true;
  document.body.classList.remove("busy");
  drawDist(), drawAnswer(), drawLeague();
  await Promise.all([loadTraces(m), loadMap()]);
}

// ---- controls -----------------------------------------------------------------
const range = (a, b, d) => Array.from({ length: Math.round((b - a) / d) + 1 }, (_, i) => a + i * d);
const CHOICES = {
  K: range(85, 115, 1).map(v => [v, "$" + v]),
  months: range(1, 12, 1).map(v => [v, v + (v === 1 ? " month" : " months")]),
  bp: [2, 5, 10, 15, 20, 25, 30, 40, 50, 60].map(v => [v, (v / 100).toFixed(2) + "%"]),
  vol: range(10, 50, 5).map(v => [v, v + "%"]),
  gamma: [0.1, 0.25, 0.5, 1, 2, 4].map(v => [Math.log10(v), v < 1 ? String(v) : v.toFixed(1)]),
  ruleA: RULES.map(r => [r.id, r.say]), ruleB: RULES.map(r => [r.id, r.say]),
};
for (const k in CHOICES) $(k).innerHTML = CHOICES[k].map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
const words = [...document.querySelectorAll(".word")], ruler = $("ruler");
// A menu is as wide as its longest choice; size each one to the words it shows, so the sentence reads as a sentence.
function fitWords() {
  for (const el of words) {
    el.parentNode.append(ruler);
    ruler.textContent = el.selectedOptions[0].text;
    el.style.width = Math.ceil(ruler.getBoundingClientRect().width) + 1 + "px";
  }
}
// The dot stays with the first word if the name wraps.
const heading = (name, c) => name.replace(/^[^\s–]+–?/, w => `<span class="dot" style="--c:${c};white-space:nowrap">${w}</span>`);
function showControls() {
  for (const k of Object.keys(defaults)) $(k).value = state[k];
  fitWords();
  const [a, b] = names();
  $("nameA").textContent = a, $("nameB").textContent = b;
  $("nameA2").innerHTML = heading(a, "var(--a)"), $("nameB2").innerHTML = heading(b, "var(--b)");
}
let timer = 0;
$("form").onsubmit = ev => ev.preventDefault();
$("form").onchange = ev => {
  const el = ev.target, rules = el.id === "ruleA" || el.id === "ruleB";
  state[el.id] = typeof defaults[el.id] === "number" ? +el.value : el.value;
  showControls();
  if (rules) {                     // every rule is already simulated
    drawDist(), drawAnswer(), drawLeague();
    loadTraces().catch(fail);
    return;
  }
  clearTimeout(timer);
  timer = setTimeout(() => refresh().catch(fail), 120);
};

let raf = 0;
const playing = on => { $("play").classList.toggle("on", on); $("play").lastChild.textContent = on ? "Pause" : "Play"; };
// The slider glides while something moves it, and counts whole looks for the keyboard.
function stop() { cancelAnimationFrame(raf); raf = 0; playing(false); $("day").step = 1; }
function play() {
  if (!traces) return;
  const n = traces.m.steps, from = (step ?? n) >= n ? 0 : step, t0 = performance.now(), rate = n / 9000;
  playing(true);
  $("day").step = "any";
  const tick = t => {
    // The first frame can be stamped slightly before the click.
    step = Math.min(n, from + Math.max(0, t - t0) * rate);
    movePath();
    if (step < n) raf = requestAnimationFrame(tick); else stop();
  };
  raf = requestAnimationFrame(tick);
}
$("play").onclick = () => raf ? stop() : play();
$("day").onpointerdown = () => { stop(); $("day").step = "any"; };
$("day").onpointerup = $("day").onpointercancel = () => { $("day").step = 1; };
$("day").oninput = ev => { if (raf) stop(); step = +ev.target.value; movePath(); };
$("another").onclick = () => { stop(); path = Math.floor(Math.random() * PATHS); step = null; loadTraces().catch(fail); };
$("worst").onclick = () => {
  if (!study) return;
  const p = study.by[state.ruleB].pnl;
  let w = 0;
  p.forEach((v, i) => { if (v < p[w]) w = i; });
  stop(), path = w, step = null;
  loadTraces().catch(fail);
};
$("when").oninput = ev => { whenFrac = ev.target.value / market().steps; loadMap().catch(fail); };

let width = 0;
const resize = new ResizeObserver(() => { if (innerWidth !== width) { width = innerWidth; drawAll(); } });
resize.observe(document.body);
showControls();
document.fonts?.ready.then(fitWords);
refresh().catch(fail);
}
