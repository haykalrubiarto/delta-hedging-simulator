// Draws the optimal no-trade region as a solid: stock price across, time in depth, shares held up.
// slices: [{ t, lo, hi }] from the sale (t = 0) to the last one shown (t = 1), each on the same price grid.
// Returns { at, box, flip }: at(position 0..1 from left to right, slice index, "lo" | "hi") and
// box(across, up, back), each 0..1, give canvas pixels; flip says the price axis runs right to left.
function drawShape(canvas, slices, { cx, cy, size, yaw = -0.62, pitch = 0.5 }) {
  const W = canvas.clientWidth, H = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = W * dpr, canvas.height = H * dpr;
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const nt = slices.length, nx = slices[0].lo.length;
  const all = slices.flatMap(s => [s.lo[0], s.lo[nx - 1], s.hi[0], s.hi[nx - 1]]);
  const bottom = Math.min(...all), top = Math.max(...all);
  // Bought options hedge the other way; flip the price axis so the solid always climbs to the right.
  const flip = slices[0].hi[0] > slices[0].hi[nx - 1], col = k => (flip ? nx - 1 - k : k);
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);

  const world = (i, k, side) => [
    (k / (nx - 1) - 0.5) * 2.5, ((slices[i][side][col(k)] - bottom) / (top - bottom) - 0.5) * 1.25, (0.5 - slices[i].t) * 2.1];
  const turn = ([x, y, z]) => {
    const a = x * cyaw + z * syaw, b = z * cyaw - x * syaw;
    return [a, y * cp - b * sp, y * sp + b * cp];   // right, up, towards the viewer
  };
  const flat = ([x, y, z]) => { const f = size * 5 / (5 - z); return [cx + x * f, cy - y * f]; };

  const grid = side => slices.map((_, i) => Array.from({ length: nx }, (_, k) => turn(world(i, k, side))));
  const hi = grid("hi"), lo = grid("lo");
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = v => { const n = Math.hypot(...v) || 1; return v.map(c => c / n); };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const key = unit([-0.75, 0.62, 0.35]), half = unit([key[0], key[1], key[2] + 1]), rim = unit([0.9, 0.35, -0.1]);

  // Satin graphite: a soft key light, a tight highlight and a faint rim.
  const tone = n => {
    if (n[2] < 0) n = n.map(c => -c);
    const v = 26 + 84 * Math.max(0, dot(n, key)) ** 2 + 135 * Math.max(0, dot(n, half)) ** 14 + 30 * Math.max(0, dot(n, rim)) ** 3;
    return Math.min(240, v);
  };
  const faces = [];
  const face = (pts, v, seam) => faces.push({ z: pts.reduce((s, p) => s + p[2], 0) / 4, pts, v, seam });
  for (const P of [hi, lo]) {
    const normal = (i, k) => unit(cross(
      sub(P[i][Math.min(nx - 1, k + 1)], P[i][Math.max(0, k - 1)]),
      sub(P[Math.max(0, i - 1)][k], P[Math.min(nt - 1, i + 1)][k])));
    const shade = P.map((r, i) => r.map((_, k) => tone(normal(i, k)) * (P === lo ? 0.62 : 1)));
    for (let i = 0; i + 1 < nt; ++i)
      for (let k = 0; k + 1 < nx; ++k)
        face([P[i][k], P[i][k + 1], P[i + 1][k + 1], P[i + 1][k]], (shade[i][k] + shade[i][k + 1] + shade[i + 1][k] + shade[i + 1][k + 1]) / 4, P === hi && k % 6 === 0);
  }
  for (const i of [0, nt - 1])           // the cut ends
    for (let k = 0; k + 1 < nx; ++k) face([lo[i][k], lo[i][k + 1], hi[i][k + 1], hi[i][k]], 74);
  for (const k of [0, nx - 1])
    for (let i = 0; i + 1 < nt; ++i) face([lo[i][k], lo[i + 1][k], hi[i + 1][k], hi[i][k]], 50);

  g.lineWidth = 0.8, g.lineJoin = "round";
  for (const f of faces.sort((a, b) => a.z - b.z)) {
    const v = f.v | 0;
    g.fillStyle = g.strokeStyle = `rgb(${v},${v + 1},${v + 3})`;
    g.beginPath();
    f.pts.forEach((p, j) => g[j ? "lineTo" : "moveTo"](...flat(p)));
    g.closePath(), g.fill(), g.stroke();
    if (f.seam) {                        // fine lines of constant price
      g.strokeStyle = "rgba(255,255,255,.13)";
      g.beginPath(), g.moveTo(...flat(f.pts[0])), g.lineTo(...flat(f.pts[3])), g.stroke();
    }
  }
  // A machined edge along the front lip.
  g.strokeStyle = "rgba(255,255,255,.75)", g.lineWidth = 1;
  const front = hi[0][nx >> 1][2] > hi[nt - 1][nx >> 1][2] ? 0 : nt - 1;
  g.beginPath(), hi[front].forEach((p, k) => g[k ? "lineTo" : "moveTo"](...flat(p))), g.stroke();
  return {
    flip,
    at: (x, i, side) => flat((side === "lo" ? lo : hi)[i][Math.round(x * (nx - 1))]),
    box: (u, v, w) => flat(turn([(u - 0.5) * 2.5, (v - 0.5) * 1.25, (0.5 - w) * 2.1])),
  };
}
