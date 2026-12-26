{
const $ = id => document.getElementById(id);
const PATHS = 20000;

// policy numbers follow `enum Policy` in cpp/params.hpp.
const RULES = [
  { id: "optimal", name: "Optimal", policy: 5 },
  { id: "corrected", name: "Corrected band", policy: 7 },
  { id: "ww", name: "Whalley–Wilmott band", policy: 4 },
  { id: "band", name: "Fixed ±0.05 band", policy: 3, width: 0.05 },
  { id: "leland", name: "Leland, every look", policy: 2 },
  { id: "delta", name: "Delta, every look", policy: 1 },
  { id: "weekly", name: "Delta, once a week", policy: 1, weekly: true },
  { id: "none", name: "No hedge", policy: 0 },
];
const rule = id => RULES.find(r => r.id === id);

const defaults = { type: "call", K: 100, months: 3, vol: 20, bp: 20, gamma: 0, looks: "1", world: "same", ruleA: "optimal", ruleB: "delta" };
const state = { ...defaults };
let path = 11, step = null, whenFrac = 0.5;

const money = (v, d = 2) => (v < -0.5 * 10 ** -d ? "−$" : "$") + Math.abs(v).toFixed(d);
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
const stairs = (xs, ys) => xs.map((x, i) => i ? `H${x.toFixed(1)}V${ys[i].toFixed(1)}` : `M${x.toFixed(1)},${ys[i].toFixed(1)}`).join("");
const area = (xs, lo, hi) => line(xs, hi) + line([...xs].reverse(), [...lo].reverse()).replace("M", "L") + "Z";
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw));
  const s = [1, 2, 5, 10].map(k => k * p).find(k => k >= raw), out = [];
  for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9; v += s) out.push(Math.abs(v) < 1e-12 ? 0 : v);
  return out;
}
const scale = (a, b, p, q) => v => p + (v - a) / (b - a) * (q - p);
const hGrid = (ts, y, W, L, R, fmt) => ts.map(t => `<path d="M${L},${y(t)}H${W - R}" stroke="var(--grid)"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${fmt(t)}</text>`).join("");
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

function drawPath() {
  if (!traces) return;
  const { m, a, b, ta, tb } = traces, el = $("path"), W = el.clientWidth, L = 46, R = 12;
  const n = m.steps, k = Math.min(step ?? n, n), days = n / state.looks;
  const x = scale(0, n, L, W - R), up = Math.min(k + 1, n + 1);
  const xs = Array.from({ length: up }, (_, i) => x(i));
  // Top: the stock.
  const Smin = Math.min(m.K, ...a.S), Smax = Math.max(m.K, ...a.S), pad = 0.08 * (Smax - Smin);
  const y1 = scale(Smin - pad, Smax + pad, 128, 24);
  // Bottom: shares held.
  const all = [...a.y, ...b.y, ...a.lo, ...a.hi], y2 = scale(Math.min(...all) - 0.03, Math.max(...all) + 0.03, 410, 176);
  const seen = arr => Array.from(arr.subarray(0, up));
  const strikeY = y1(m.K);
  let g = `<text class="name" x="${L}" y="14">Stock price</text>` + hGrid(ticks(Smin - pad, Smax + pad, 3), y1, W, L, R, t => "$" + t)
    + `<path d="M${L},${strikeY}H${W - R}" stroke="var(--mute)" stroke-dasharray="3 4"/><text x="${W - R}" y="${strikeY - 5}" text-anchor="end">strike</text>`
    + `<path d="${line(xs, seen(a.S).map(y1))}" fill="none" stroke="var(--ink)" stroke-width="1.8"/>`
    + `<text class="name" x="${L}" y="166">Shares held per option</text>` + hGrid(ticks(Math.min(...all), Math.max(...all), 4), y2, W, L, R, t => +t.toFixed(2));
  const inner = Math.min(up, n);
  g += `<path d="${area(xs.slice(0, inner), seen(a.lo).slice(0, inner).map(y2), seen(a.hi).slice(0, inner).map(y2))}" fill="var(--a)" opacity=".2"/>`
    + `<path d="${stairs(xs, seen(b.y).map(y2))}" fill="none" stroke="var(--b)" stroke-width="1.8"/>`
    + `<path d="${stairs(xs, seen(a.y).map(y2))}" fill="none" stroke="var(--a)" stroke-width="2.6"/>`
    + `<circle cx="${x(k)}" cy="${y1(a.S[k])}" r="4.5" fill="var(--ink)" stroke="var(--bg)" stroke-width="2"/>`
    + xTicks(ticks(0, days, W < 500 ? 4 : 7).filter(Number.isInteger), t => x(t * state.looks), 432, t => t ? "day " + t : "start");
  plot(el, 440, g, px => {
    const i = Math.max(0, Math.min(k, Math.round((px - L) / (W - R - L) * n)));
    return { x: x(i), html: `Day ${(i / state.looks).toFixed(state.looks > 1 ? 1 : 0)}, stock ${money(a.S[i])}<br>${names()[0]}: ${a.y[i].toFixed(3)} shares<br>${names()[1]}: ${b.y[i].toFixed(3)} shares` };
  });
  $("day").max = n, $("day").value = k, fill($("day"));
  $("dayout").textContent = `${Math.round(k / state.looks)} of ${days}`;
  $("race").innerHTML = cssRow(["Trades", ta.trades[k], tb.trades[k]])
    + cssRow(["Costs paid", money(ta.costs[k]), money(tb.costs[k])])
    + cssRow(["Shares held", a.y[k].toFixed(2), b.y[k].toFixed(2)])
    + cssRow(["P&amp;L", money(a.pnl[k]), money(b.pnl[k])]);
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
  const g = [1, 0].map(i => `<path d="${shape(bins[i])}Z" fill="${colour[i]}" opacity=".16"/><path d="${shape(bins[i])}" fill="none" stroke="${colour[i]}" stroke-width="2"/>`).join("")
    + (lo < 0 && hi > 0 ? `<path d="M${x(0)},10V${H - 30}" stroke="var(--mute)" stroke-dasharray="3 4"/>` : "")
    + `<path d="M${L},${H - 30}H${W - R}" stroke="var(--rule)"/>` + xTicks(ticks(lo, hi, W < 500 ? 4 : 8).filter(t => x(t) > 26 && x(t) < W - 26), x, H - 10, t => money(t, hi - lo < 6 ? 2 : 0));
  plot(el, H, g, px => {
    const i = Math.floor((px - L) / (W - L - R) * N);
    if (i < 0 || i >= N) return null;
    return { x: x(lo + (i + 0.5) * w), html: `P&amp;L ${money(lo + i * w)} to ${money(lo + (i + 1) * w)}<br>${names()[0]}: ${bins[0][i].toFixed(1)}% of markets<br>${names()[1]}: ${bins[1][i].toFixed(1)}% of markets` };
  });
  $("distKey").innerHTML = names().map((nm, i) => `<span style="--c:${colour[i]}">${nm}</span>`).join("");
  const row = (label, f) => cssRow([label, f(A), f(B)]);
  $("stats").innerHTML = row("Mean P&amp;L", r => money(r.mean)) + row("Typical swing (std)", r => money(r.std))
    + row("Mean loss, worst 5%", r => money(r.cvar95)) + row("Costs paid", r => money(r.cost)) + row("Trades", r => r.trades.toFixed(0));
  const d = A.cvar95 - B.cvar95;
  $("distNote").textContent = Math.abs(d) < 0.005 ? "The two rules have the same average loss in their worst 5% of markets."
    : `In its worst 5% of markets, ${names()[d < 0 ? 0 : 1]} loses ${money(Math.abs(d))} less per option than ${names()[d < 0 ? 1 : 0]}.`;
}

// Best rule at the left; each pin sits at its extra cost over the best.
$("gap").innerHTML = RULES.map(r => `<div class="pin off" title="${r.name}"><i></i><span></span></div>`).join("");
function drawGap() {
  if (!study) return;
  const matched = state.world === "same", key = matched ? "ce" : "cvar95";
  const best = Math.min(...RULES.map(r => study.by[r.id][key])), over = r => study.by[r.id][key] - best;
  const sorted = RULES.map(over).sort((p, q) => p - q);
  const cap = Math.max(1.08 * Math.max(over(rule(state.ruleA)), over(rule(state.ruleB))), 1.15 * sorted[5], 0.01), hidden = [];
  RULES.forEach((r, i) => {
    const pin = $("gap").children[i], v = over(r), off = v > cap;
    if (off) hidden.push(r.name);
    pin.className = "pin" + (off ? " off" : r.id === state.ruleA ? " a" : r.id === state.ruleB ? " b" : "");
    pin.title = `${r.name}: ${money(v)} over the best rule`;
    if (!off) pin.style.setProperty("--x", 100 * v / cap + "%");
    const label = pin.lastChild, W = $("gap").clientWidth, x = W * v / cap;
    label.textContent = `${r.name}, ${v === 0 ? "the best here" : v < 0.005 ? "under 1¢ more" : money(v) + " more"}`;
    // Centre the label on its dot, but keep it inside the strip.
    const half = label.offsetWidth / 2;
    label.style.setProperty("--shift", Math.max(-6, Math.min(W + 6 - 2 * half, x - half)) - x + "px");
  });
  // Colour the distance between the two hedgers, in the colour of the worse one.
  const [va, vb] = [state.ruleA, state.ruleB].map(id => over(rule(id)));
  $("gap").style.setProperty("--from", 100 * Math.min(va, vb) / cap + "%");
  $("gap").style.setProperty("--to", 100 * Math.max(va, vb) / cap + "%");
  $("gap").style.setProperty("--far", va > vb ? "var(--a)" : "var(--b)");
  $("gapNote").textContent = (matched ? "Risk-adjusted cost" : "Mean loss in the worst 5% of markets") + " per option, compared with the best rule. Each dot is a rule."
    + (hidden.length ? ` Off the scale: ${hidden.join(", ")}.` : "");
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
    const c = r.id === state.ruleA ? "var(--a)" : r.id === state.ruleB ? "var(--b)" : "var(--grey)";
    const w = Math.max(0, Math.min(100, 100 * s[key] / cap));
    return `<tr style="--c:${c}">` + [r.name, `<i style="width:${w}%"></i>`, money(s[key]), money(s[key] - best), money(s.cost), s.trades.toFixed(0)].map(v => `<td>${v}</td>`).join("") + "</tr>";
  }).join("");
  $("timing").textContent = `Solved the optimal hedge in ${study.solver.ms.toFixed(0)} ms and simulated ${(RULES.length * PATHS).toLocaleString("en")} hedged options in ${study.simMs.toFixed(0)} ms on this device. Bars that run full width are cut off.`;
}

function drawMap() {
  if (!mapData) return;
  const { S, bands: [opt, cor, ww], m } = mapData, el = $("map"), W = el.clientWidth, H = 400, L = 46, R = 12;
  const lo = Math.min(...opt.lo, ...ww.lo, ...cor.lo), hi = Math.max(...opt.hi, ...ww.hi, ...cor.hi);
  const x = scale(S[0], S[S.length - 1], L, W - R), y = scale(lo - 0.02, hi + 0.02, H - 48, 26), xs = Array.from(S, x);
  const ln = (v, c, w, dash = "") => `<path d="${line(xs, Array.from(v, y))}" fill="none" stroke="${c}" stroke-width="${w}" ${dash}/>`;
  const g = `<text class="name" x="${L}" y="14">Shares held per option</text>` + hGrid(ticks(lo, hi, 5), y, W, L, R, t => +t.toFixed(2))
    + `<path d="${area(xs, Array.from(opt.lo, y), Array.from(opt.hi, y))}" fill="var(--a)" opacity=".2"/>`
    + ln(ww.lo, "var(--grey)", 2) + ln(ww.hi, "var(--grey)", 2) + ln(opt.lo, "var(--a)", 2.4) + ln(opt.hi, "var(--a)", 2.4)
    + ln(cor.lo, "var(--b)", 1.8, 'stroke-dasharray="6 4"') + ln(cor.hi, "var(--b)", 1.8, 'stroke-dasharray="6 4"')
    + xTicks(ticks(S[0], S[S.length - 1], W < 500 ? 4 : 8).filter(t => x(t) > L + 10 && x(t) < W - 26), x, H - 28, t => "$" + t)
    + `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Stock price (strike $${m.K})</text>`;
  plot(el, H, g, px => {
    const i = Math.max(0, Math.min(S.length - 1, Math.round((px - L) / (W - R - L) * (S.length - 1))));
    const f = b => `${b.lo[i].toFixed(3)} to ${b.hi[i].toFixed(3)}`;
    return { x: xs[i], html: `Stock ${money(S[i])}<br>Optimal: ${f(opt)}<br>Corrected: ${f(cor)}<br>Whalley–Wilmott: ${f(ww)}` };
  });
}
let slices = null;
function drawHero() {
  if (!slices) return;
  const el = $("shape"), W = el.clientWidth, narrow = W < 720, stage = document.querySelector(".stage");
  const H = document.querySelector(".hero").offsetHeight;
  const { at, box, flip } = narrow
    ? drawShape(el, slices, { cx: W * 0.53, cy: stage.offsetTop + 165, size: Math.min(W * 0.25, 125) })
    : drawShape(el, slices, { cx: W * 0.7, cy: H * 0.47, size: Math.min(W * 0.16, 210) });
  const g = el.getContext("2d");
  g.lineWidth = 1, g.lineCap = "round";
  const line = ([a, b], [c, d]) => { g.beginPath(), g.moveTo(a, b), g.lineTo(c, d), g.stroke(); };

  // Axes, from a corner just outside the solid.
  const o = [-0.07, 0, -0.05], tip = [[0.27, 0, -0.05], [-0.07, 0.52, -0.05], [-0.07, 0, 0.42]];
  g.font = `${narrow ? 11 : 12}px Geist, system-ui, sans-serif`;
  g.strokeStyle = "rgba(255,255,255,.42)", g.fillStyle = "#c4c6ca";
  ["Stock price", "Shares held", "Time"].forEach((name, i) => {
    const from = box(...o), to = box(...tip[i]);
    line(from, to);
    const [a, b] = i === 0 && flip ? [to, from] : [from, to];    // the arrow points to higher values
    const t = Math.atan2(b[1] - a[1], b[0] - a[0]);
    for (const s of [-1, 1]) line(b, [b[0] - 6 * Math.cos(t + s * 0.5), b[1] - 6 * Math.sin(t + s * 0.5)]);
    const half = g.measureText(name).width / 2;
    g.textAlign = "center";
    g.fillText(name, Math.max(12 + half, to[0] + [narrow ? 0 : 7 + half, 0, -4 - half][i]), to[1] + [narrow ? 16 : 6, -8, -7][i]);
  });

  // One slice through the front face: its top, its middle and its bottom each say what to do.
  const x = 0.6, top = at(x, 0, "hi"), low = at(x, 0, "lo"), mid = [(top[0] + low[0]) / 2, (top[1] + low[1]) / 2];
  g.strokeStyle = "#fff", g.lineWidth = 2;
  line(top, low);
  g.strokeStyle = "rgba(255,255,255,.75)", g.lineWidth = 1;
  const right = W - $("noteIn").offsetWidth - (narrow ? 14 : 36), up = top[1] - (narrow ? 84 : 108), down = low[1] + (narrow ? 38 : 52);
  line(top, [top[0], up]), line(mid, [right - 8, mid[1]]), line(low, [low[0], down]);
  g.fillStyle = "#fff";
  for (const [a, b] of [top, low]) g.beginPath(), g.arc(a, b, 3.5, 0, 7), g.fill();
  const put = (id, left, y) => { $(id).style.left = left + "px", $(id).style.top = y + "px"; };
  put("noteTop", top[0] - 6, up - $("noteTop").offsetHeight - 5);
  put("noteIn", right, mid[1] - 10);
  put("noteLow", low[0] - 6, down + 4);
}
const drawAll = () => { drawHero(); drawPath(); drawDist(); drawGap(); drawLeague(); drawMap(); };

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

// The region for the model at the top. It stops at 90% of the option's life: in the last
// days the region flares open deep in the money, which the map below shows in full.
async function loadShape(m) {
  const v = version, last = Math.round(0.9 * (m.steps - 1)), w = 2.2 * m.sigma_h * Math.sqrt(m.T), S = Float64Array.from({ length: 121 }, (_, j) => m.K * Math.exp(w * (j / 60 - 1)));
  const steps = [...new Set(Array.from({ length: 44 }, (_, i) => Math.round((1 - (1 - i / 43) ** 1.7) * last)))];
  const got = await Promise.all(steps.map(step => run("bands", { market: m, rules: [args(rule("optimal"))], step, S })));
  if (v !== version) return;
  slices = got.map(([b], i) => ({ t: steps[i] / last, lo: b.lo, hi: b.hi }));
  drawHero();
}

async function refresh() {
  const v = ++version, m = market();
  step = null, stop();
  document.body.classList.add("busy");
  const r = await run("study", { market: m, rules: RULES.map(args) });
  if (v !== version) return;
  study = { ...r, by: Object.fromEntries(RULES.map((q, i) => [q.id, r.results[i]])) };
  $("error").hidden = true;
  document.body.classList.remove("busy");
  drawDist(), drawGap(), drawLeague();
  await Promise.all([loadShape(m), loadTraces(m), loadMap()]);
}

// ---- controls -----------------------------------------------------------------
const LABEL = { K: v => "$" + v, months: v => v + (v == 1 ? " month" : " months"), vol: v => v + "%", bp: v => (v / 100).toFixed(2) + "%", gamma: v => (10 ** v).toPrecision(2) };
$("ruleA").innerHTML = $("ruleB").innerHTML = RULES.map(r => `<option value="${r.id}">${r.name}</option>`).join("");
// The dot stays with the first word if the name wraps.
const heading = (name, c) => name.replace(/^\S+/, w => `<span class="dot" style="--c:${c};white-space:nowrap">${w}</span>`);
function showControls() {
  for (const k of Object.keys(defaults)) $(k).value = state[k];
  for (const k in LABEL) $(k).previousElementSibling.querySelector("output").textContent = LABEL[k](state[k]), fill($(k));
  $("setup").textContent = [$("type").selectedOptions[0].text, ...["K", "months", "vol"].map(k => LABEL[k](state[k]))].join(", ");
  const [a, b] = names();
  $("nameA").innerHTML = $("nameA2").innerHTML = heading(a, "var(--a)");
  $("nameB").innerHTML = $("nameB2").innerHTML = heading(b, "var(--b)");
}
let timer = 0;
$("form").onsubmit = ev => ev.preventDefault();
$("form").oninput = ev => {
  const el = ev.target;
  state[el.id] = el.type === "range" ? +el.value : el.value;
  showControls();
  clearTimeout(timer);
  timer = setTimeout(() => refresh().catch(fail), 120);
};
for (const k of ["ruleA", "ruleB"]) $(k).onchange = ev => {
  state[k] = ev.target.value;
  showControls(), drawDist(), drawGap(), drawLeague();
  loadTraces().catch(fail);
};

let raf = 0;
const playing = on => { $("play").classList.toggle("on", on); $("play").lastChild.textContent = on ? "Pause" : "Play"; };
function stop() { cancelAnimationFrame(raf); raf = 0; playing(false); }
function play() {
  if (!traces) return;
  const n = traces.m.steps, from = (step ?? n) >= n ? 0 : step, t0 = performance.now(), rate = n / 9000;
  playing(true);
  const tick = t => {
    // The first frame can be stamped slightly before the click.
    step = Math.min(n, from + Math.floor(Math.max(0, t - t0) * rate));
    drawPath();
    if (step < n) raf = requestAnimationFrame(tick); else stop();
  };
  raf = requestAnimationFrame(tick);
}
$("play").onclick = () => raf ? stop() : play();
$("day").oninput = ev => { stop(); step = +ev.target.value; drawPath(); };
$("another").onclick = () => { stop(); path = Math.floor(Math.random() * PATHS); step = null; loadTraces().catch(fail); };
$("worst").onclick = () => {
  if (!study) return;
  const p = study.by[state.ruleA].pnl;
  let w = 0;
  p.forEach((v, i) => { if (v < p[w]) w = i; });
  stop(), path = w, step = null;
  loadTraces().catch(fail);
};
$("when").oninput = ev => { whenFrac = ev.target.value / market().steps; loadMap().catch(fail); };

// Beside the results the settings are always open; stacked above them they fold away.
const narrow = matchMedia("(max-width:1020px)"), foldSettings = () => { $("settings").open = !narrow.matches; };
narrow.onchange = foldSettings, foldSettings();

let width = 0;
const resize = new ResizeObserver(() => { if (innerWidth !== width) { width = innerWidth; drawAll(); } });
resize.observe(document.body);
showControls();
refresh().catch(fail);
}
