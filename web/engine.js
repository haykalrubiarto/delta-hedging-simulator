// Runs the C++ engine (as WebAssembly) in a worker so the page never freezes.
function workerMain(WASM_BASE64) {
  // Same order as `struct Params` in cpp/params.hpp.
  const FIELDS = ["S0", "K", "T", "r", "is_call", "position", "sigma_h", "world", "mu", "sigma",
    "v0", "kappa", "theta", "xi", "rho", "jump_rate", "jump_mean", "jump_std", "lambda", "gamma",
    "policy", "every", "width", "steps", "paths", "seed", "threads"];
  const SUMMARY = ["mean", "std", "se", "ce", "var95", "cvar95", "skew", "cost", "trades", "turnover"];
  const module = new WebAssembly.Module(Uint8Array.from(atob(WASM_BASE64), c => c.charCodeAt(0)));
  // The engine does no I/O; the C++ runtime still names a few system calls.
  const imports = {};
  for (const i of WebAssembly.Module.imports(module)) (imports[i.module] ??= {})[i.name] = () => 0;
  const e = new WebAssembly.Instance(module, imports).exports;
  e._initialize?.();

  const view = (ptr, n) => new Float64Array(e.memory.buffer, ptr, n);
  const params = e.dh_alloc(FIELDS.length), info = e.dh_alloc(16);
  const pack = m => view(params, FIELDS.length).set(FIELDS.map(f => m[f] ?? 0));
  const withBuffer = (n, f) => { const p = e.dh_alloc(n); try { return f(p); } finally { e.dh_free(p); } };

  let policy = 0, policyKey = "", policyInfo = {};
  function solve(m) {
    const key = ["S0", "K", "T", "r", "is_call", "position", "sigma_h", "lambda", "gamma", "steps"].map(f => m[f]).join();
    if (key === policyKey) return;
    if (policy) e.dh_policy_free(policy);
    const t = performance.now();
    pack(m);
    policy = e.dh_solve(params, m.steps, Math.max(1, Math.ceil(400 / m.steps)), 160);
    e.dh_policy_info(policy, info);
    const v = view(info, 5);
    policyInfo = { price: v[4], ms: performance.now() - t };
    policyKey = key;
  }

  function simulate(m) {
    pack(m);
    return withBuffer(m.paths, pnl => {
      e.dh_simulate(params, policy, info, pnl, 0, 0, 0, 0);
      const s = Object.fromEntries(SUMMARY.map((k, i) => [k, view(info, 10)[i]]));
      s.pnl = view(pnl, m.paths).slice();
      return s;
    });
  }

  function replay(m, path) {
    pack(m);
    const n = m.steps + 1;
    return withBuffer(6 * n, p => {
      e.dh_replay(params, policy, path, p);
      return Object.fromEntries(["S", "lo", "hi", "y", "delta", "pnl"].map((k, i) => [k, view(p + 8 * n * i, n).slice()]));
    });
  }

  function bands(m, step, S) {
    pack(m);
    const n = S.length;
    return withBuffer(3 * n, p => {
      view(p, n).set(S);
      e.dh_band(params, policy, step, p, n, p + 8 * n, p + 16 * n);
      return { lo: view(p + 8 * n, n).slice(), hi: view(p + 16 * n, n).slice() };
    });
  }

  const jobs = {
    study({ market, rules }) {
      if (rules.some(r => r.policy === 5)) solve(market);  // the others never read the optimum
      const t = performance.now();
      const results = rules.map(r => simulate({ ...market, ...r }));
      return { results, solver: policyInfo, simMs: performance.now() - t };
    },
    // Each job solves first (a no-op if nothing changed), so a late request can
    // never read a policy that belongs to different settings.
    replay({ market, rules, path }) { solve(market); return rules.map(r => replay({ ...market, ...r }, path)); },
    bands({ market, rules, step, S }) { solve(market); return rules.map(r => bands({ ...market, ...r }, step, S)); },
  };
  onmessage = ({ data: { id, kind, args } }) => {
    try { postMessage({ id, ok: jobs[kind](args) }); }
    catch (err) { postMessage({ id, error: String(err) }); }
  };
}

function startEngine() {
  const src = `(${workerMain})(${JSON.stringify(WASM_BASE64)})`;
  const worker = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" })));
  const waiting = new Map();
  let next = 0;
  const failAll = msg => { for (const w of waiting.values()) w.reject(new Error(msg)); waiting.clear(); };
  worker.onerror = ev => failAll(ev.message || "the engine could not start");
  worker.onmessage = ({ data }) => {
    const w = waiting.get(data.id);
    waiting.delete(data.id);
    data.error ? w.reject(new Error(data.error)) : w.resolve(data.ok);
  };
  return (kind, args) => new Promise((resolve, reject) => {
    waiting.set(++next, { resolve, reject });
    worker.postMessage({ id: next, kind, args });
  });
}
