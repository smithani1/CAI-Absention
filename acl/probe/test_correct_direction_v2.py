import sys, numpy as np
import correct_direction as cd, correct_direction_v2 as c2, b3_utils as b3
rng = np.random.default_rng(2); n, d, F = 120, 200, []
def ok(k, c, v=""):
    print(("PASS " if c else "FAIL ") + k, v); F.append(k) if not c else None
it = np.array(["BM%04d" % i for i in range(n)]); ctx = cd.PairCtx(it, 400, 20, 20); u = b3.unit(rng.standard_normal(d)); base = rng.standard_normal((n, d))
mk = lambda e: np.r_[base + .4 * rng.standard_normal((n, d)) + e / 2 * u, base + .4 * rng.standard_normal((n, d)) - e / 2 * u]
X = mk(5); r = c2.retention(X, X + .1 * rng.standard_normal(X.shape), ctx); ok("kept INTACT", r["rule_result"] == "INTACT", r["retention"])
r = c2.retention(X, mk(0), ctx); ok("erased WEAKENED", r["rule_result"] == "WEAKENED", r["transfer"])
k = np.ones(n, bool); k[:8] = False; ok("sensitivity keeps 112", c2.retention(X, X, ctx, k)["n_problems"] == 112)
half = np.array(["A", "B"] * 60); S = {"P0": {"R": X[:n], "Rx": X[n:]}, "P1": {"R": X[:n] - 2.5 * u, "Rx": X[n:] + 0 * u}}
s = c2.shifts(S, it, half, 200, 200); ok("R shift toward Rx, half a gap", s["P1"]["R"]["raw"] < 0 and abs(s["P1"]["R"]["gap_units"] + .5) < .1, s["P1"]["R"]["gap_units"]); ok("Rx unmoved", abs(s["P1"]["Rx"]["raw"]) < 1e-9)
sys.exit(bool(F))
