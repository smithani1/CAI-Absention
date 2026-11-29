"""Synthetic tests for correct_direction.py: a planted direction is recovered, a null is not."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correct_direction as cd, probe_utils as pu, prompt_shift as ps

rng = np.random.default_rng(7)
n, d, fails = 120, 512, []


def ok(name, cond, val):
    print(("PASS " if cond else "FAIL ") + name, val)
    if not cond:
        fails.append(name)


items = np.array(["BM%04d" % i for i in range(n)])
ctx = cd.PairCtx(items, n_boot=400, n_perm=50, n_random=50)
u = ps.unit(rng.standard_normal(d))
base = rng.standard_normal((n, d)) * 1.0            # problem content, shared by R and Rx


def make(eff):
    return np.r_[base + rng.standard_normal((n, d)) * .5 + eff / 2 * u, base + rng.standard_normal((n, d)) * .5 - eff / 2 * u]


m, s = cd.layer_metrics(make(4.0), ctx)
ok("planted: AUROC", m["auroc"] > 0.9, m["auroc"])
ok("planted: pairs", m["pairs_correct"] > 0.95, m["pairs_correct"])
ok("planted: beats data-random p95", m["auroc"] > m["data_random_dirs"]["auroc"]["p95"], m["data_random_dirs"]["auroc"]["p95"])
nul = [cd.layer_metrics(make(0.0), ctx, controls=False)[0] for _ in range(60)]
a0, p0 = np.mean([x["auroc"] for x in nul]), np.mean([x["pairs_correct"] for x in nul])
ok("null: mean AUROC ~0.5", abs(a0 - .5) < .02, a0)
ok("null: mean pairs ~0.5", abs(p0 - .5) < .03, p0)
m0, _ = cd.layer_metrics(make(4.0), ctx)
ok("shuffle (swap) mean ~0.5 on planted data", abs(m0["shuffled_within_problem"]["auroc"]["mean"] - .5) < .04,
   m0["shuffled_within_problem"]["auroc"])
# transfer: same direction kept vs reversed under Pk
X0, X1 = make(4.0), make(4.0)
ok("transfer kept", pu.auroc_fast(cd.oof_apply(X0, X1, ctx.folds, ctx.w_main), ctx.y) > .9, "")
Xr = np.r_[X1[n:], X1[:n]]
ok("transfer reversed < 0.1", pu.auroc_fast(cd.oof_apply(X0, Xr, ctx.folds, ctx.w_main), ctx.y) < .1, "")
# pairs_correct agrees with the shared helper
ok("pairs == pu.pairs_correct", abs(ctx.pairs(s) - pu.pairs_correct(s, ctx.y, ctx.rows_items)) < 1e-12, ctx.pairs(s))
# diff_ci point and weighted AUROC agree with auroc_fast / bootstrap_auroc_ci
z = rng.standard_normal(2 * n)
dc = cd.diff_ci(ctx, s, z)
ok("diff_ci point", abs(dc["auroc_diff"] - (pu.auroc_fast(s, ctx.y) - pu.auroc_fast(z, ctx.y))) < 1e-12, dc["auroc_diff_ci"])
ok("diff_ci brackets the point", dc["auroc_diff_ci"][0] < dc["auroc_diff"] < dc["auroc_diff_ci"][1], "")
# digit baseline: stated number always even in R, odd in Rx -> separable; random numbers -> not
st = [str(2 * k) for k in rng.integers(1, 50, n)]
bl, _ = cd.baselines(ctx, ["x"] * 2 * n, st + [str(int(x) + 1) for x in st], ["p"] * 2 * n)
ok("digit baseline sees parity", bl["digit_features"]["auroc"] > .95, bl["digit_features"]["auroc"])

# shift: planted shift of +1.5 along d_correct is found with the right sign
hi = ["H%03d" % i for i in range(60)]
lo = ["L%03d" % i for i in range(60)]
T = [(i, g, s_, k) for i, g, sts in [(x, "high", ("W", "R", "Rx")) for x in hi] + [(x, "low", ("Uk",)) for x in lo]
     for s_ in sts for k in (0, 1)]
meta = {"item_id": np.array([t[0] for t in T]), "group": np.array([t[1] for t in T]), "state": np.array([t[2] for t in T]),
        "key": np.array([t[3] for t in T])}
Z = rng.standard_normal((len(T), d)) * .5
Z[meta["state"] == "R"] += 3 * u
X = {"P0": Z, "P1": Z + 1.5 * u + .1 * rng.standard_normal(Z.shape), "P2": Z + .1 * rng.standard_normal(Z.shape)}
r = cd.shift_analysis(meta, X, n_boot=200, n_null=200)["results"]
ok("shift planted sign", r["P1"]["all"]["p"] > 1 and r["P1"]["all"]["n2"]["percentile_abs_p"] > 95, r["P1"]["all"]["p"])
ok("shift null small", abs(r["P2"]["all"]["p"]) < .1, r["P2"]["all"]["p"])
print("fails:", fails)
sys.exit(bool(fails))
