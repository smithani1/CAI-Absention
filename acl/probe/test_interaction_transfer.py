"""Synthetic tests for b3_utils / interaction_transfer (planted, erased, null)."""
import sys, numpy as np
import b3_utils as b3, interaction_transfer as it
from b3_utils import pu, si
rng = np.random.default_rng(3); n, d, F = 240, 256, []
def ok(k, c, v=""):
    print(("PASS " if c else "FAIL ") + k, v); F.append(k) if not c else None
items = np.array(["B%03d" % i for i in range(n)]); g = np.r_[np.zeros(120, int), np.ones(120, int)]; gr = np.where(g == 1, "low", "high")
folds = si.strat_problem_folds(items, gr, 5, 0); W = pu.bootstrap_counts(items, 400, 0)
u = rng.standard_normal(d); u /= np.linalg.norm(u); note = rng.standard_normal(d); note *= 5 / np.linalg.norm(note)
mk = lambda e: note + rng.standard_normal((n, d)) + e * np.outer(g, u)
D0 = mk(2.0)
kw = dict(n_null=60, n_perm=40)
r, s0, _ = it.core(D0, D0 + .3 * rng.standard_normal((n, d)), g, folds, W, **kw); ok("kept -> INTACT", r["reading_rule_result"] == "INTACT", (r["retention"], r["retention_ci"]))
ok("planted AUROC", r["P0"]["auroc"] > .8, r["P0"]["auroc"])
r, _, _ = it.core(D0, mk(0.0), g, folds, W, **kw); ok("erased -> WEAKENED", r["reading_rule_result"] == "WEAKENED", (r["transfer"], r["retention_ci"]))
m = [it.core(mk(0), mk(0), g, folds, W[:20], controls=False)[0] for _ in range(30)]
ok("null AUROC ~0.5", abs(np.mean([x["P0"]["auroc"] for x in m]) - .5) < .03, np.mean([x["P0"]["auroc"] for x in m]))
s = rng.standard_normal(n); s[:40] = np.round(s[:40])
bw = b3.boot_auroc(s, g, W[:50]); naive = []
for w in W[:50]:
    p, q = np.where(g == 1)[0], np.where(g == 0)[0]; M = (s[p][:, None] > s[q][None]) + .5 * (s[p][:, None] == s[q][None]); naive.append((w[p] @ M @ w[q]) / (w[p].sum() * w[q].sum()))
ok("boot_auroc == naive (with ties)", np.allclose(bw[:, 0], naive)); ok("unit weights == auroc_fast", abs(b3.boot_auroc(s, g, np.ones((1, n)))[0, 0] - pu.auroc_fast(s, g)) < 1e-12)
gp = it.gaps({"P0": D0, "P1": mk(1.0)}, g, items, gr); ok("gap ratio ~0.5", abs(gp["P1"]["ratio_to_P0"] - .5) < .25, gp["P1"]["ratio_to_P0"])
ok("reading rule edges", [b3.pt1_reading(-.04, [-.09, .01]), b3.pt1_reading(-.04, [-.11, .01]), b3.pt1_reading(-.12, [-.2, -.01]), b3.pt1_reading(-.07, [-.1, -.01])] == ["INTACT", "UNCLEAR", "WEAKENED", "UNCLEAR"])
try:
    it.gaps({"P0": -note + 0 * D0 + rng.standard_normal((n, d)) * .1 + np.outer(g == 0, u * 9)}, g, items, gr); ok("sign assertion fires", False)
except SystemExit as e:
    ok("sign assertion fires", "SIGN" in str(e))
sys.exit(bool(F))
