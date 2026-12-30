"""The engine the page ships (web/engine.wasm.js, called through web/engine.js) must agree with the native one.

Catches a forgotten `make wasm` and inputs listed in a different order in C++, Python and JavaScript.
"""
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from deltahedge import Market, replay, simulate, solve_optimal
from deltahedge.engine import _SUMMARY, POLICIES, WORLDS

WEB = Path(__file__).resolve().parents[1] / "web"
STEP = 7
NODE = """
const fs = require("fs"), [market, rules, step] = JSON.parse(fs.readFileSync(0));
const code = ["engine.wasm.js", "engine.js"].map(f => fs.readFileSync(f, "utf8")).join("\\n");
let reply;
globalThis.postMessage = m => { if (m.error) throw new Error(m.error); reply = m.ok; };
(0, eval)(code + "\\nworkerMain(WASM_BASE64)");
const ask = (kind, args) => (onmessage({ data: { kind, args: { market, rules, ...args } } }), reply);
const unsolved = ask("study", { rules: rules.slice(0, -1) });  // as the page's helper engines run it
const study = ask("study"), paths = ask("replay", { path: 3 });
const bands = rules.map((r, i) => ask("bands", { rules: [r], step, S: [paths[i].S[step]] })[0]);
console.log(JSON.stringify({ unsolved, study, paths, bands }, (k, v) => ArrayBuffer.isView(v) ? [...v] : v));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("world", WORLDS)
def test_page_engine_agrees_with_the_native_engine(world):
    # No two inputs share a value, so any mix-up changes the answer.
    m = Market(S0=100, K=97, T=0.4, r=0.03, is_call=False, position=1, sigma_h=0.22, world=world, mu=0.05, sigma=0.27,
               v0=0.06, kappa=2.5, theta=0.045, xi=0.35, rho=-0.6, jump_rate=1.5, jump_mean=-0.04, jump_std=0.08,
               cost=0.003, gamma=0.7, every=3, width=0.9, steps=50, paths=2000, seed=5, threads=1)
    names = [p for p in POLICIES if p != "optimal"] + ["optimal"]
    market = {**asdict(m), "lambda": m.cost, "world": WORLDS[world], "is_call": 0}
    out = subprocess.run(["node", "-e", NODE], cwd=WEB, text=True, capture_output=True,
                         input=json.dumps([market, [{"policy": POLICIES[p]} for p in names], STEP]))
    assert out.returncode == 0, out.stderr
    page = json.loads(out.stdout)
    assert page["unsolved"]["results"] == page["study"]["results"][:-1]
    optimal = solve_optimal(m, refine=8, ny=160)  # the grid web/engine.js uses for 50 steps
    for name, study, path, band in zip(names, page["study"]["results"], page["paths"], page["bands"]):
        rule = m.with_(policy=name)
        native = simulate(rule, optimal)
        for k in _SUMMARY:
            assert study[k] == pytest.approx(getattr(native, k), rel=1e-6, abs=1e-6), (name, k)
        for k, v in replay(rule, 3, optimal).items():
            assert np.allclose(path[k], v, rtol=1e-6, atol=1e-6), (name, k)
            if k in ("lo", "hi") and name not in ("unhedged", "fixed", "leland"):  # those do not look at step 7
                assert band[k][0] == pytest.approx(v[STEP], abs=1e-6), (name, k)
