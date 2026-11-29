"""Synthetic tests for placebo_note and prompt_controls."""
import sys, numpy as np
import b3_utils as b3, placebo_note as pn, prompt_controls as pc
from b3_utils import pu, si
rng = np.random.default_rng(11); d, F = 200, []
def ok(k, c, v=""):
    print(("PASS " if c else "FAIL ") + k, v); F.append(k) if not c else None
n = 240; items = np.array(["B%03d" % i for i in range(n)]); g = np.r_[np.zeros(120, int), np.ones(120, int)]; gr = np.where(g == 1, "low", "high"); folds = si.strat_problem_folds(items, gr, 5, 0); W = pu.bootstrap_counts(items, 300, 0)
u = b3.unit(rng.standard_normal(d)); v = b3.unit(rng.standard_normal(d)) * 4
base = rng.standard_normal((n, d)); noise = lambda: .7 * rng.standard_normal((n, d))
dummy = rng.standard_normal(n); fe = {"A": {"e_answer_features": dummy}, "B": {"e_answer_features": dummy}}; tx = {"A": dummy, "B": dummy}; ln = {"A": {"f": dummy}, "B": {"f": dummy}}
def run(eKn, eKw=2.):
    H = {"K-": base + noise(), "K+": base + v + 2. * np.outer(g, u) + noise(), "Kn": base + .5 * v + eKn * np.outer(g, u) + noise(), "Kw": base + v + np.where(g == 1, 2., eKw)[:, None] * np.where(g == 1, 1, 1)[:, None] * u + noise()}
    return pn.analyse(H, g, items, folds, W, fe, tx, ln, n_null=60, n_perm=40)
a = run(0.); ok("placebo without effect -> SPECIFIC", a["PT2_rule_result"] == "SPECIFIC", a["PT2_inputs"])
b = run(2.); ok("placebo with the full effect -> GENERIC", b["PT2_rule_result"] == "GENERIC", (b["PT2_inputs"]["A"], b["PT2_inputs"]["Kplus"]))
k = run(0., 2.)["Kw_exploratory"]; ok("Kw low prediction held / high away detected", k["low_prediction_held"] and k["high_prediction_held"], (k["low_Kw_minus_Kplus"], k["high_Kw_minus_Kplus"]))
k = run(0., 0.)["Kw_exploratory"]; ok("Kw high not away -> not held", not k["high_prediction_held"])
ok("shuffled ~0.5", a["B"]["baselines"]["c_shuffled"]["p95"] < .62, a["B"]["baselines"]["c_shuffled"])
# prompt controls
T = [(i, s, kk) for i, gg in zip(items, g) for s in (("Uk",) if gg else ("W", "R")) for kk in (0, 1)]
it = np.array([t[0] for t in T]); st = np.array([t[1] for t in T]); ke = np.array([t[2] for t in T]); half = np.array(["A" if int(i[1:]) % 2 else "B" for i in it])
gg = (st == "Uk").astype(int); X0 = .2 * rng.standard_normal((len(T), d)) + np.outer(ke, v) + 2. * np.outer(ke * gg, u)
def mk(**s): return {"P0": X0, **{p: X0 + s.get(p, 0.) * u + .1 * rng.standard_normal(X0.shape) for p in pc.PROMPTS}}
r = pc.analyse(mk(P1=-2, P1a=-2, P1b=-2, P1c=-2, P2=-2), it, st, ke, half, 300, 300)
ok("withhold-only shift -> WITHHOLD-SPECIFIC", r["PT3_C1"]["PT3_rule_result"] == "WITHHOLD-SPECIFIC", r["PT3_C1"]["gap_units"])
ok("gap units ~ -1", abs(r["prompts"]["P1a"]["all"]["d_int"]["gap_units"] + 1) < .3, r["prompts"]["P1a"]["all"]["d_int"]["gap_units"])
r = pc.analyse(mk(**{p: -2 for p in pc.PROMPTS}), it, st, ke, half, 300, 300); ok("same shift everywhere -> GENERIC", r["PT3_C1"]["PT3_rule_result"] == "GENERIC", r["PT3_C1"]["gap_units_ci"])
r = pc.analyse(mk(P1a=2, P1b=2, P1c=2), it, st, ke, half, 300, 300); ok("wrong sign -> UNCLEAR", r["PT3_C1"]["PT3_rule_result"] == "UNCLEAR")
try:
    Xb = {"P0": X0 - 6 * np.outer(ke, u)}; pc.analyse(Xb, it, st, ke, half, 10, 10); ok("sign assertion fires", False)
except SystemExit as e: ok("sign assertion fires", "SIGN" in str(e))
sys.exit(bool(F))
