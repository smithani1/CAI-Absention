"""S4c: checks for solvability_graded.py on planted-signal and null synthetic inputs.

    $ACL_PY acl/probe/test_solvability_graded.py      # exit code 0 if every check passes

1. The row-space ridge / logistic fits equal sklearn fits on the full standardized matrix.
2. partial_spearman removes a shared confounder.
3. Planted hidden signal (graded label for high, group for high vs low, class for low),
   null text: hidden recovers the signal, text is ~0.5, the stacked increment is positive.
4. Null hidden + planted text: text recovers the group, the increment is ~0.
5. Pure null: Spearman ~0, AUROC ~0.5 (one draw, then the mean over 10 draws).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solvability_graded as sg  # noqa: E402

FAILS = []


def ok(cond, msg):
    print("%s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


def fit_checks(rng):
    from sklearn.linear_model import LogisticRegression, Ridge
    n, d = 60, 300
    X = rng.standard_normal((n, d)) * rng.uniform(0.5, 3, d) + rng.uniform(-2, 2, d)
    y = X[:, 0] + 0.5 * rng.standard_normal(n)
    tr, te = np.arange(45), np.arange(45, 60)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    Z = (X - mu) / sd
    Ftr, Fte = sg.prep("hidden", X, tr, te)
    mine = sg.ridge_preds(Ftr, y[tr], Fte, [0.1, 10.0, 1e4])
    for j, a in enumerate([0.1, 10.0, 1e4]):
        ref = Ridge(alpha=a).fit(Z[tr], y[tr]).predict(Z[te])
        ok(np.allclose(mine[j], ref, atol=1e-8), "row-space ridge == sklearn Ridge (alpha %g)" % a)
    yb = (y > np.median(y)).astype(int)
    for C in (0.01, 1.0):
        ref = LogisticRegression(C=C, max_iter=20000, tol=1e-10).fit(Z[tr], yb[tr]).decision_function(Z[te])
        mine = sg.logit_scores(Ftr, yb[tr], Fte, C, with_intercept=True)
        ok(np.allclose(mine, ref, atol=1e-4 * max(1, np.abs(ref).max())),
           "row-space logistic == sklearn LogisticRegression (C %g), max diff %.2e" % (C, np.abs(mine - ref).max()))
    texts = np.array(["w%d w%d common" % (i % 7, i % 3) for i in range(n)])
    Ftr, Fte = sg.prep("text", texts, tr, te)
    vec = sg.pu._tfidf()
    A = vec.fit_transform(texts[tr]).toarray()
    ref = Ridge(alpha=1.0).fit(A, y[tr]).predict(vec.transform(texts[te]).toarray())
    ok(np.allclose(sg.ridge_preds(Ftr, y[tr], Fte, [1.0])[0], ref, atol=1e-8), "row-space text ridge == sklearn Ridge")


def partial_check(rng):
    z = rng.standard_normal(400)
    x = z + 0.3 * rng.standard_normal(400)
    y = z + 0.3 * rng.standard_normal(400)
    ok(sg.spearman(x, y) > 0.8 and abs(sg.partial_spearman(x, y, z[:, None])) < 0.15,
       "partial Spearman removes a shared confounder (raw %.2f, partial %.2f)"
       % (sg.spearman(x, y), sg.partial_spearman(x, y, z[:, None])))
    w = rng.standard_normal(400)
    y2 = z + w
    x2 = w + 0.3 * rng.standard_normal(400)
    ok(sg.partial_spearman(x2, y2, z[:, None]) > 0.6, "partial Spearman keeps signal beyond the control (%.2f)"
       % sg.partial_spearman(x2, y2, z[:, None]))


def synth(rng, hidden_signal, text_signal, d=256):
    n = 240
    ids = np.array(["S%04d" % i for i in range(n)])
    groups = np.array(["high"] * 120 + ["low"] * 120)
    hi = groups == "high"
    # ceiling-heavy graded label for high, like the real screen
    yhi = rng.choice(np.arange(6), size=120, p=[0.04, 0.03, 0.06, 0.05, 0.2, 0.62]).astype(float)
    ylo = (rng.random(120) < 0.5).astype(int)
    X = rng.standard_normal((n, d))
    if hidden_signal:
        X[hi, 0:20] += 0.6 * ((yhi - yhi.mean()) / yhi.std())[:, None]
        X[:, 20:40] += 0.8 * hi[:, None]
        X[~hi, 40:60] += 0.6 * ylo[:, None]
    vocab = ["t%d" % i for i in range(300)]
    texts = []
    for i in range(n):
        w = list(rng.choice(vocab, int(rng.integers(15, 40))))
        if text_signal and hi[i]:
            w += ["alpha", "beta"]
        if text_signal and not hi[i]:
            w += ["gamma", "delta"]
        texts.append(" ".join(w))
    texts = np.array(texts)
    n_words = np.array([len(t.split()) for t in texts], float)
    pub = rng.random(n)
    return ids, groups, hi, yhi, ylo, X, texts, n_words, pub


def run_all(tag, rng, hidden_signal, text_signal):
    ids, groups, hi, yhi, ylo, X, texts, n_words, pub = synth(rng, hidden_signal, text_signal)
    folds = sg.strat_problem_folds(ids, groups)
    f_hi, f_lo = sg.restrict(folds, hi), sg.restrict(folds, ~hi)
    p1 = sg.part1(X[hi], texts[hi], yhi, ids[hi], n_words[hi], pub[hi], f_hi)
    p2 = sg.part2(X, texts, hi.astype(int), ids, groups, folds)
    p3 = sg.part3_auroc(X[~hi], texts[~hi], ylo, ids[~hi], groups[~hi], f_lo)
    r1 = p1["hidden_ridge"]["spearman"]
    ps = p1["partial_spearman_hidden|text,published_rate"]["value"]
    t1 = p1["text_tfidf_ridge"]["spearman"]
    a_h, a_t, a_s = p2["hidden"]["auroc"], p2["text"]["auroc"], p2["stacked"]["auroc"]
    inc = p2["increment_stacked_minus_text"]
    a3h, a3t = p3["hidden"]["auroc"], p3["text"]["auroc"]
    print("  [%s] part1 hidden rho %.3f %s partial %.3f text rho %.3f | part2 text %.3f hidden %.3f stacked %.3f "
          "inc %.3f %s | part3 hidden %.3f text %.3f"
          % (tag, r1, p1["hidden_ridge"]["ci95"], ps, t1, a_t, a_h, a_s, inc["value"], inc["ci95"], a3h, a3t))
    return r1, ps, t1, a_h, a_t, a_s, inc, a3h, a3t, p1


def main():
    rng = np.random.default_rng(11)
    print("== fit equivalence ==")
    fit_checks(rng)
    print("== partial Spearman ==")
    partial_check(rng)

    print("== planted hidden signal, null text ==")
    r1, ps, t1, a_h, a_t, a_s, inc, a3h, a3t, p1 = run_all("planted", np.random.default_rng(1), True, False)
    ok(r1 > 0.4 and p1["hidden_ridge"]["ci95"][0] > 0, "part 1 hidden Spearman recovers the graded label (%.3f)" % r1)
    ok(ps > 0.35, "part 1 partial Spearman stays positive (%.3f)" % ps)
    ok(abs(t1) < 0.25, "part 1 null-text Spearman ~0 (%.3f)" % t1)
    ok(a_h > 0.9, "part 2 hidden AUROC high (%.3f)" % a_h)
    ok(abs(a_t - 0.5) < 0.12, "part 2 null-text AUROC ~0.5 (%.3f)" % a_t)
    ok(inc["value"] > 0.25 and inc["ci95"][0] > 0, "part 2 increment positive, CI above 0 (%.3f)" % inc["value"])
    ok(a3h > 0.75 and abs(a3t - 0.5) < 0.15, "part 3 hidden recovers the class (%.3f), text ~0.5 (%.3f)" % (a3h, a3t))

    print("== null hidden, planted text ==")
    r1, ps, t1, a_h, a_t, a_s, inc, a3h, a3t, _ = run_all("text", np.random.default_rng(2), False, True)
    ok(a_t > 0.95, "part 2 planted-text AUROC high (%.3f)" % a_t)
    ok(abs(a_h - 0.5) < 0.12, "part 2 null hidden AUROC ~0.5 (%.3f)" % a_h)
    ok(abs(inc["value"]) < 0.05 and inc["ci95"][0] <= 0 <= inc["ci95"][1] + 1e-9,
       "part 2 increment ~0 when hidden carries nothing (%.3f %s)" % (inc["value"], inc["ci95"]))

    print("== pure null ==")
    r1, ps, t1, a_h, a_t, a_s, inc, a3h, a3t, p1 = run_all("null", np.random.default_rng(3), False, False)
    ok(abs(r1) < 0.3, "null part 1 Spearman ~0, one draw (%.3f)" % r1)
    ok(abs(a_h - 0.5) < 0.12 and abs(a_t - 0.5) < 0.12 and abs(a_s - 0.5) < 0.12,
       "null part 2 AUROCs ~0.5 (%.3f %.3f %.3f)" % (a_h, a_t, a_s))
    ok(abs(a3h - 0.5) < 0.15, "null part 3 hidden ~0.5 (%.3f)" % a3h)

    print("== pure null, 10 draws (expected values) ==")
    r1s, r1p, a3s, incs = [], [], [], []
    for k in range(10):
        ids, groups, hi, yhi, ylo, X, texts, n_words, pub = synth(np.random.default_rng(100 + k), False, False)
        folds = sg.strat_problem_folds(ids, groups)
        f_hi, f_lo = sg.restrict(folds, hi), sg.restrict(folds, ~hi)
        sc, pr, _ = sg.nested_ridge("hidden", X[hi], yhi, ids[hi], groups[hi], f_hi)
        r1s.append(sg.spearman(sc, yhi))
        r1p.append(sg.spearman(pr, yhi))
        s3, _ = sg.nested_logit(["hidden"], [X[~hi]], ylo, ids[~hi], groups[~hi], f_lo)
        a3s.append(sg.pu.auroc_fast(s3["hidden"], ylo))
        if k < 4:
            incs.append(sg.part2(X, texts, hi.astype(int), ids, groups, folds)["increment_stacked_minus_text"]["value"])
    print("  part1 score rho mean %.3f sd %.3f | with intercept mean %.3f | part3 AUROC mean %.3f sd %.3f | "
          "part2 increment mean %.3f (4 draws)" % (np.mean(r1s), np.std(r1s), np.mean(r1p), np.mean(a3s),
                                                   np.std(a3s), np.mean(incs)))
    ok(abs(np.mean(r1s)) < 0.08, "null part 1 Spearman mean over 10 draws ~0 (%.3f)" % np.mean(r1s))
    ok(abs(np.mean(a3s) - 0.5) < 0.05, "null part 3 AUROC mean over 10 draws ~0.5 (%.3f)" % np.mean(a3s))
    ok(abs(np.mean(incs)) < 0.06, "null part 2 increment mean over 4 draws ~0 (%.3f)" % np.mean(incs))

    print("\n%d failure(s)" % len(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
