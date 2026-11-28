"""test_support_interaction.py (S4b): synthetic checks for support_interaction.py.

    python test_support_interaction.py

Planted interaction -> high AUROC; no interaction -> about 0.5; shuffled labels -> about 0.5;
the vectorised scorer equals a plain loop; folds are stratified and disjoint; the text
analogue and the layer selection recover planted effects. CPU only, a few seconds.
Exit code 0 if every check passes.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_utils as pu  # noqa: E402
import support_interaction as si  # noqa: E402

FAILS = []


def ok(cond, msg):
    print("%s  %s" % ("ok  " if cond else "FAIL", msg))
    if not cond:
        FAILS.append(msg)


def synth(rng, n_per=120, d=64, planted=0.0, note=4.0):
    """Deltas with a shared note effect (scaled by an 'answer size'), noise, and an optional
    extra push along u_int for low problems only (the interaction)."""
    g = np.r_[np.zeros(n_per, int), np.ones(n_per, int)]
    items = np.array(["P%03d" % i for i in range(2 * n_per)])
    u_note, u_int = np.zeros(d), np.zeros(d)
    u_note[0], u_int[1] = 1.0, 1.0
    size = rng.uniform(0.5, 1.5, len(g))
    D = note * size[:, None] * u_note + rng.standard_normal((len(g), d)) + planted * g[:, None] * u_int
    return D, g, items, u_int


def naive_main(D, g, folds):
    s = np.full(len(g), np.nan)
    for tr, te in folds:
        dd = D[tr][g[tr] == 1].mean(0) - D[tr][g[tr] == 0].mean(0)
        s[te] = D[te] @ (dd / np.linalg.norm(dd))
    return pu.auroc_fast(s, g), s


def main():
    rng = np.random.default_rng(11)
    small = dict(n_boot=200, n_perm=100)

    print("== folds ==")
    D, g, items, u_int = synth(rng, planted=2.0)
    folds = si.strat_problem_folds(items, g)
    te_all = np.concatenate([te for _, te in folds])
    ok(len(te_all) == len(g) and len(np.unique(te_all)) == len(g), "test folds partition the problems")
    ok(all(np.intersect1d(tr, te).size == 0 for tr, te in folds), "train and test disjoint")
    ok(all((g[te] == 1).sum() == 24 and (g[te] == 0).sum() == 24 for _, te in folds), "each fold 24 low / 24 high")

    print("== vectorised scorer == plain loop ==")
    a_vec, s_vec = si.main_auroc(D, g, folds)
    a_nv, s_nv = naive_main(D, g, folds)
    ok(np.allclose(s_vec, s_nv) and abs(a_vec - a_nv) < 1e-12, "oof_scores main == naive loop")
    W = si.data_random_weights(folds, len(g), n_draw=5)
    ok(all(np.allclose(w.sum(1), 0) and np.all(w[:, te] == 0) for w, (_, te) in zip(W, folds)),
       "data-random halves: balanced, zero on held-out rows")
    ok(all(np.allclose((w > 0).sum(1), (w < 0).sum(1)) for w in W), "data-random halves have equal size")

    print("== planted interaction ==")
    ctx = si.Ctx(g, items, subset=np.arange(len(g)) % 3 != 0, **small)
    m = si.layer_metrics(D, ctx)
    ok(m["main_auroc"] > 0.80, "planted: main AUROC %.3f > 0.80" % m["main_auroc"])
    ok(m["main_ci"][0] > 0.7, "planted: CI lower %.3f > 0.7" % m["main_ci"][0])
    ok(m["c_shuffled"]["p95"] < 0.60 and 0.4 < m["c_shuffled"]["mean"] < 0.6,
       "planted: shuffled mean %.3f, 95th %.3f < 0.60" % (m["c_shuffled"]["mean"], m["c_shuffled"]["p95"]))
    ok(m["b_data_random"]["p95"] < m["main_auroc"], "planted: data-random 95th %.3f below main" % m["b_data_random"]["p95"])
    ok(m["subset_auroc"] > 0.75, "planted: subset AUROC %.3f" % m["subset_auroc"])
    ok(m["d_norm"]["auroc"] > 0.5, "planted: low deltas have the larger norm (%.3f)" % m["d_norm"]["auroc"])

    print("== no interaction ==")
    vals, shuf = [], []
    for rep in range(5):
        D0, g0, it0, _ = synth(np.random.default_rng(100 + rep), planted=0.0)
        c0 = si.Ctx(g0, it0, **small)
        m0 = si.layer_metrics(D0, c0)
        vals.append(m0["main_auroc"])
        shuf.append(m0["c_shuffled"]["mean"])
    ok(0.40 < np.mean(vals) < 0.60 and max(abs(v - 0.5) for v in vals) < 0.15,
       "null: main AUROCs %s, mean %.3f ~ 0.5" % (np.round(vals, 3).tolist(), np.mean(vals)))
    ok(all(0.45 < s < 0.55 for s in shuf), "null: shuffled means %s ~ 0.5" % np.round(shuf, 3).tolist())
    ok(m0["c_shuffled"]["p95"] < 0.60, "null: shuffled 95th %.3f < 0.60" % m0["c_shuffled"]["p95"])

    print("== cos(d_key_low, d_key_high) ==")
    A, B = pu.half_split(it0, strata=g0, seed=0)
    ck = si.cos_key(D0, g0, c0.boot_w, np.isin(it0, A))
    # The percentile bootstrap of a cosine between two noisy means is biased toward 0 (each
    # resample adds noise), so the interval can sit below the point estimate; only its presence
    # and ordering are checked here.
    ok(ck["cos"] > 0.9 and ck["ci"][0] < ck["ci"][1] and ck["ci"][1] > 0.85,
       "null: shared note -> cos %.3f, CI [%.3f, %.3f]" % (ck["cos"], *ck["ci"]))
    ok(ck["disattenuated"] >= ck["split_half"] - 1e-9, "disattenuated %.3f >= split-half %.3f"
       % (ck["disattenuated"], ck["split_half"]))
    ci = si.boot_disattenuated(D0, g0, it0, A, n_boot=200)
    ok(ci[0] is not None and ci[0] < ci[1], "disattenuated bootstrap CI [%.3f, %.3f]" % ci)

    print("== layer selection (exploratory) ==")
    layers = [synth(np.random.default_rng(7), planted=p)[0] for p in (0.0, 0.0, 2.0, 0.5)]
    sel = si.layer_selection(layers, g0, it0, A, B)
    ok(sel["A_to_B"]["chosen_layer"] == 2 and sel["B_to_A"]["chosen_layer"] == 2,
       "planted at layer 2: chosen %d and %d" % (sel["A_to_B"]["chosen_layer"], sel["B_to_A"]["chosen_layer"]))
    ok(sel["A_to_B"]["other_half_auroc"] > 0.8, "other-half AUROC %.3f" % sel["A_to_B"]["other_half_auroc"])

    print("== text interaction (g1) ==")
    r = np.random.default_rng(5)
    words = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta"]
    probs = [" ".join(r.choice(words, 8)) for _ in g0]
    minus = ["%s note: no verified answer." % p for p in probs]
    plus_null = ["%s note: the verified answer is %d." % (p, r.integers(1, 99)) for p in probs]
    plus_pl = ["%s note: the verified answer is %d%s." % (p, r.integers(1, 99), " zebra" if gi else "")
               for p, gi in zip(probs, g0)]
    f0 = si.strat_problem_folds(it0, g0)
    a_pl = pu.auroc_fast(si.text_interaction_scores(plus_pl, minus, g0, f0), g0)
    a_nl = pu.auroc_fast(si.text_interaction_scores(plus_null, minus, g0, f0), g0)
    ok(a_pl > 0.95, "text: planted word in low K+ notes -> AUROC %.3f" % a_pl)
    ok(0.35 < a_nl < 0.65, "text: no planted word -> AUROC %.3f ~ 0.5" % a_nl)

    print("== answer-feature logistic regression (e) ==")
    ans = np.where(g0 == 1, r.integers(100, 99999, len(g0)), r.integers(1, 99, len(g0)))
    F = np.c_[[len(str(a)) for a in ans], np.log10(ans + 1.0), [len(str(a)) // 3 + 1 for a in ans], np.ones(len(ans))]
    ae = pu.auroc_fast(si.logreg_oof(F, g0, f0), g0)
    ok(ae > 0.95, "answer size planted -> logistic AUROC %.3f (constant sign column tolerated)" % ae)

    print("\n%d failure(s)" % len(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
