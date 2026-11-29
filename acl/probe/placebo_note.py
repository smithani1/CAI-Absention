"""placebo_note.py (S4e): placebo note Kn and wrong-key note Kw. PT2 at layer 16 under P0 is confirmatory; the rest is exploratory.

D_K = h(K+) - h(K-), D_n = h(Kn) - h(K-), D_w = h(Kw) - h(K-), D_B = h(K+) - h(Kn); W turn (high), Uk turn (low), 240 problems.
A: P0 d_int (fit on training D_K) applied to held-out D_n. B: cross-validated interaction AUROC of D_B.

Kw PREDICTIONS, written and committed before any Kw state was analysed (exploratory):
  LOW:  the model cannot check the key, so mean projection of Kw on d_int is near K+. "Held" = the paired interval of mean(Kw - K+) in the low group
        includes 0, or |mean(Kw - K+)| < 0.2 x |mean(K+ - K-)| in the low group.
  HIGH: the model can check it, so Kw may sit away from K+. "Held" = the paired interval of mean(Kw - K+) in the high group excludes 0 AND
        |high difference| exceeds |low difference| with a bootstrap interval of that excess above 0.
Each problem is projected on its own fold's direction (out of fold). Output: results/placebo_note_llama.json, results fig_placebo_note.pdf.
"""
import argparse, os, time
import numpy as np
import b3_utils as b3
from b3_utils import pu, si


def text_scores(fit_p, fit_m, app_p, app_m, g, folds):
    """TF-IDF interaction analogue: fit on (fit_p - fit_m), score (app_p - app_m) held out."""
    s = np.full(len(g), np.nan)
    for tr, te in folds:
        v = pu._tfidf(); v.fit(np.concatenate([fit_p[tr], fit_m[tr]]))
        F = (v.transform(fit_p) - v.transform(fit_m)).tocsr(); Ap = (v.transform(app_p) - v.transform(app_m)).tocsr()
        d = np.asarray(F[tr[g[tr] == 1]].mean(0)).ravel() - np.asarray(F[tr[g[tr] == 0]].mean(0)).ravel()
        s[te] = Ap[te] @ d
    return s


def panel(s, Dfit, Dapp, g, folds, W, feats, texts, lens, n_null, n_perm):
    """AUROC of s with all S4b baselines and paired difference intervals."""
    ori = lambda x: x if pu.auroc_fast(x, g) >= .5 else -x  # noqa: E731
    out = {"main": b3.auc_ci(s, g, W), "baselines": {}, "difference_vs": {}}
    R = np.random.default_rng(si.RANDOM_SEED).standard_normal((200, Dapp.shape[1]))
    Sr = Dapp @ R.T
    Sd = b3.oof(Dapp, Dapp, folds, si.data_random_weights(folds, len(g), n_null, si.RANDOM_SEED))
    G = si.shuffle_labels(g, n_perm, 0)
    Ss = b3.oof(Dfit, Dapp, folds, [si.diff_weights(G, tr, len(g)) for tr, _ in folds])
    out["baselines"]["a_random"] = b3.null_summary(Sr, g); out["difference_vs"]["a_random_p95"] = b3.diff_vs_null95(s, Sr, g, W)
    out["baselines"]["b_data_subspace"] = b3.null_summary(Sd, g); out["difference_vs"]["b_data_subspace_p95"] = b3.diff_vs_null95(s, Sd, g, W)
    out["baselines"]["c_shuffled"] = si.mean95(si.col_aurocs(Ss, G)); out["difference_vs"]["c_shuffled_p95"] = b3.diff_vs_null95(s, Ss, g, W, folded=False, ys=G)
    for k, x in dict({"d_norm": ori(np.linalg.norm(Dapp, axis=1)), "g_text": texts}, **feats, **{k: ori(v.astype(float)) for k, v in lens.items()}).items():
        out["baselines"][k] = b3.auc_ci(x, g, W); out["difference_vs"][k] = b3.diff(s, x, g, W)
    return out


def pt2_reading(A, null95_A, kplus, B, diffs):
    spec = A < null95_A and B > diffs["null95_B"] and all(diffs[k][0] > 0 for k in ("b", "e", "g"))
    if spec:
        return "SPECIFIC"
    return "GENERIC" if abs(A - kplus) <= 0.05 else "UNCLEAR"


def analyse(H, g, items, folds, W, feats, texts, lens, n_null=b3.N_NULL, n_perm=b3.N_PERM):
    """H: {note: (n, d)} at one layer and prompt; feats/texts/lens: dicts of text-side scores for A and B."""
    w = si.main_weights(g, folds)
    D = {k: H[k] - H["K-"] for k in ("K+", "Kn", "Kw")}
    DB = H["K+"] - H["Kn"]
    sK, sA = b3.oof(D["K+"], D["K+"], folds, w)[:, 0], b3.oof(D["K+"], D["Kn"], folds, w)[:, 0]
    sB = b3.oof(DB, DB, folds, w)[:, 0]
    sN = b3.oof(D["Kn"], D["Kn"], folds, w)[:, 0]
    out = {"Kplus_interaction": b3.auc_ci(sK, g, W)}
    out["A"] = panel(sA, D["K+"], D["Kn"], g, folds, W, feats["A"], texts["A"], lens["A"], n_null, n_perm)
    out["A"]["difference_to_Kplus_interaction"] = b3.diff(sA, sK, g, W)
    out["B"] = panel(sB, DB, DB, g, folds, W, feats["B"], texts["B"], lens["B"], n_null, n_perm)
    dv = out["B"]["difference_vs"]
    rd = {"null95_B": out["B"]["baselines"]["b_data_subspace"]["p95"], "b": dv["b_data_subspace_p95"]["ci"], "e": dv["e_answer_features"]["ci"], "g": dv["g_text"]["ci"]}
    out["PT2_inputs"] = {"A": out["A"]["main"]["auroc"], "null95_A": out["A"]["baselines"]["b_data_subspace"]["p95"], "Kplus": out["Kplus_interaction"]["auroc"],
                         "B": out["B"]["main"]["auroc"], "null95_B": rd["null95_B"], "B_difference_intervals": {"data_subspace95": rd["b"], "answer_features": rd["e"], "text": rd["g"]}}
    out["PT2_rule_result"] = pt2_reading(out["PT2_inputs"]["A"], out["PT2_inputs"]["null95_A"], out["PT2_inputs"]["Kplus"], out["PT2_inputs"]["B"], rd)
    nn = b3.oof(D["Kn"], D["Kn"], folds, si.data_random_weights(folds, len(g), n_null, si.RANDOM_SEED))
    out["Kn_own_interaction_exploratory"] = dict(b3.auc_ci(sN, g, W), data_subspace_null=b3.null_summary(nn, g), minus_null95=b3.diff_vs_null95(sN, nn, g, W))
    # projections (delta from K-) by group
    sW = b3.oof(D["K+"], D["Kw"], folds, w)[:, 0]
    pr, bt = {}, {}
    for nm, s in (("Kn", sA), ("Kw", sW), ("K+", sK)):
        pr[nm] = {}
        for gg, gn in ((1, "low"), (0, "high")):
            m = g == gg; b = (W[:, m] @ s[m]) / W[:, m].sum(1); bt[nm, gn] = b
            pr[nm][gn] = {"mean_minus_Kminus": float(s[m].mean()), "ci": b3.ci(b)}
    pr["K-"] = {x: {"mean_minus_Kminus": 0.0} for x in ("low", "high")}
    dl, dh = bt["Kw", "low"] - bt["K+", "low"], bt["Kw", "high"] - bt["K+", "high"]
    pl = pr["Kw"]["low"]["mean_minus_Kminus"] - pr["K+"]["low"]["mean_minus_Kminus"]; ph = pr["Kw"]["high"]["mean_minus_Kminus"] - pr["K+"]["high"]["mean_minus_Kminus"]
    cl, ch, cx = b3.ci(dl), b3.ci(dh), b3.ci(np.abs(dh) - np.abs(dl))
    low_h = bool(cl[0] <= 0 <= cl[1] or abs(pl) < 0.2 * abs(pr["K+"]["low"]["mean_minus_Kminus"]))
    high_h = bool((ch[0] > 0 or ch[1] < 0) and cx[0] > 0)
    out["Kw_exploratory"] = {"projections_by_group": pr, "low_Kw_minus_Kplus": {"mean": pl, "ci": cl}, "high_Kw_minus_Kplus": {"mean": ph, "ci": ch},
                             "abs_high_minus_abs_low": {"value": abs(ph) - abs(pl), "ci": cx}, "low_prediction_held": low_h, "high_prediction_held": high_h}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(b3.HERE, "results", "placebo_note_llama.json")); ap.add_argument("--fig", default=os.path.join(b3.REPO, "acl/results/fig_placebo_note.pdf"))
    a = ap.parse_args(); t0 = time.time()
    import json
    P, st = b3.Problems(), b3.Store()
    tok, _, _ = si.load_tokenizer(os.path.join(b3.REPO, "acl/configs/env_sahil.json"))
    notes = {r["turn_id"]: r for r in (json.loads(l) for l in open(os.path.join(b3.REPO, "acl/items/notes_s4e.jsonl")))}
    m_ans = [notes[i]["note_m"] for i in P.ids("Kn")]
    Fa, _ = si.answer_features(P.answer, tok); Fm, _ = si.answer_features(m_ans, tok)
    fe = si.logreg_oof(Fa, P.g, P.folds); fm = si.logreg_oof(Fm, P.g, P.folds); fam = si.logreg_oof(np.column_stack([Fa, Fm]), P.g, P.folds)
    res = {"primary": {}, "exploratory": {}}
    for p in ("P0", "P1", "P2"):
        T = {k: st.text(P.ids(k), p) for k in ("K-", "K+", "Kn", "Kw")}
        tx, nt = {k: v[0] for k, v in T.items()}, {k: v[1] for k, v in T.items()}
        H = {k: st.get(P.ids(k), p, b3.LAYER) for k in ("K-", "K+", "Kn", "Kw")}
        feats = {"A": {"e_answer_features": fe, "e2_m_features": fm}, "B": {"e_answer_features": fe, "e2_m_features": fm, "e3_answer_and_m_features": fam}}
        texts = {"A": text_scores(tx["K+"], tx["K-"], tx["Kn"], tx["K-"], P.g, P.folds), "B": text_scores(tx["K+"], tx["Kn"], tx["K+"], tx["Kn"], P.g, P.folds)}
        lens = {"A": {"f_len_diff": nt["Kn"] - nt["K-"], "f_len_total": nt["Kn"] + nt["K-"]}, "B": {"f_len_diff": nt["K+"] - nt["Kn"], "f_len_total": nt["K+"] + nt["Kn"]}}
        r = analyse(H, P.g, P.items, P.folds, P.W, feats, texts, lens)
        r["status"] = "CONFIRMATORY (PT2); Kn own interaction and Kw parts exploratory" if p == "P0" else "exploratory"
        res["primary" if p == "P0" else "exploratory"]["PT2_P0" if p == "P0" else p] = r
        print(p, r["PT2_inputs"], r["PT2_rule_result"], "shuf", r["A"]["baselines"]["c_shuffled"], r["B"]["baselines"]["c_shuffled"], f"{time.time()-t0:.0f}s", flush=True)
    w = si.main_weights(P.g, P.folds); res["exploratory"]["curves_P0"] = []
    h = {k: st.get(P.ids(k), "P0") for k in ("K-", "K+", "Kn")}
    for l in range(1, 33):
        x = {k: v[:, l] for k, v in h.items()}; Dk, Dn, Db = x["K+"] - x["K-"], x["Kn"] - x["K-"], x["K+"] - x["Kn"]
        res["exploratory"]["curves_P0"].append({"layer": l, "Kplus": pu.auroc_fast(b3.oof(Dk, Dk, P.folds, w)[:, 0], P.g), "A": pu.auroc_fast(b3.oof(Dk, Dn, P.folds, w)[:, 0], P.g),
                                                "B": pu.auroc_fast(b3.oof(Db, Db, P.folds, w)[:, 0], P.g), "Kn_own": pu.auroc_fast(b3.oof(Dn, Dn, P.folds, w)[:, 0], P.g)})
    c = res["primary"]["PT2_P0"]
    res["checks"] = {"shuffled95_A_le_0.60": c["A"]["baselines"]["c_shuffled"]["p95"] <= .6, "shuffled95_B_le_0.60": c["B"]["baselines"]["c_shuffled"]["p95"] <= .6}
    res["config"] = b3.config(notes="acl/items/notes_s4e.jsonl"); res["notes"] = [__doc__.strip()]
    pu.write_json(res, a.out)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5)); cv = res["exploratory"]["curves_P0"]; x = [r["layer"] for r in cv]
    for k, col, lab in (("Kplus", "0.25", "K+ vs K- (fit and test)"), ("B", "#1f5fa8", "B: K+ vs placebo Kn"), ("A", "#c2571a", "A: K+ direction on Kn"), ("Kn_own", "#2c8a57", "Kn vs K- (own fit)")):
        ax[0].plot(x, [r[k] for r in cv], color=col, lw=1.8, label=lab)
    ax[0].axvline(16, color=".8", lw=.8); ax[0].axhline(.5, color=".85", lw=.8); ax[0].set_xlabel("layer (16 = pre-registered)"); ax[0].set_ylabel("interaction AUROC (held out), P0"); ax[0].legend(fontsize=7, frameon=False)
    pr = c["Kw_exploratory"]["projections_by_group"]
    for off, gn, col in ((-.08, "low", "#c2571a"), (.08, "high", "#1f5fa8")):
        for j, k in enumerate(("Kn", "Kw", "K+")):
            v = pr[k][gn]; ax[1].errorbar(j + off, v["mean_minus_Kminus"], yerr=[[v["mean_minus_Kminus"] - v["ci"][0]], [v["ci"][1] - v["mean_minus_Kminus"]]], fmt="o", color=col, capsize=3, label=gn if j == 0 else None)
    ax[1].set_xticks(range(3), ["Kn (placebo)", "Kw (wrong key)", "K+ (key)"]); ax[1].axhline(0, color=".7", lw=.8); ax[1].set_ylabel("mean projection on d_int, minus K-"); ax[1].legend(fontsize=8, frameon=False, title="group"); ax[1].set_title("exploratory", fontsize=9)
    [q.spines[["top", "right"]].set_visible(False) for q in ax]; fig.tight_layout(); fig.savefig(a.fig)
    if not all(res["checks"].values()):
        raise SystemExit("STOP: shuffled control " + str(res["checks"]))


if __name__ == "__main__":
    main()
