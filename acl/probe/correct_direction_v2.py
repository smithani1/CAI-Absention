"""correct_direction_v2.py (S4f): R vs Rx with the redrawn (v2) wrong numbers. PT4 (K+, P0 direction tested under P1, layer 16) is confirmatory;
everything else is exploratory. Folds = registered folds (cv_fold), halves = items_v2 half.

Under K+ correctness can be read by matching the note's number with the student's number: a lexical "numbers match" feature scores 1.0 (reported). The claim is that the
information is present in the state before the reply, not that it beats text.
Sensitivity (exploratory): PT4 without the 8 pairs whose R and Rx token counts differ (amendment 2).
"""
import argparse, csv, json, os, re, time
import numpy as np
import b3_utils as b3
import prompt_shift as ps
import correct_direction as cd
from b3_utils import pu, si

ALL = ["P0", "P1", "P2", "N1", "N2", "P1a", "P1b", "P1c", "PA"]


def digit4(stated):
    v = np.array([int(x) for x in stated], float)
    return np.column_stack([v, [len(x.lstrip("-")) for x in stated], np.abs(v) % 10, np.abs(v) % 2])


def retention(X0, Xk, ctx, keep=None):
    """P0-fit out-of-fold AUROC on Xk minus on X0, paired bootstrap over problems. keep: problem mask applied at evaluation only."""
    s0, sk = cd.oof_apply(X0, X0, ctx.folds, ctx.w_main), cd.oof_apply(X0, Xk, ctx.folds, ctx.w_main)
    m = np.ones(2 * ctx.n, bool) if keep is None else np.r_[keep, keep]
    y, W = ctx.y[m], ctx.boot[:, m]
    d = b3.diff(sk[m], s0[m], y, W)
    n = int(m.sum() // 2); pr = lambda s: float(((s[m][:n] > s[m][n:]) + .5 * (s[m][:n] == s[m][n:])).mean())  # noqa: E731
    return {"P0": b3.auc_ci(s0[m], y, W), "transfer": b3.auc_ci(sk[m], y, W), "P0_pairs": pr(s0), "transfer_pairs": pr(sk), "retention": d["diff"], "retention_ci": d["ci"],
            "rule_result": b3.pt1_reading(d["diff"], d["ci"]), "n_problems": n}


def shifts(S, hi, half, n_boot=b3.N_BOOT, n_null=b3.N_NULL):
    """S: {prompt: {"R": (n,d), "Rx": (n,d)}} K+ states. Direction fit on one half under P0, shift of R and Rx measured on the other."""
    A = half == "A"; W = b3.within_half_weights(hi, np.array(["h"] * len(hi)), A, n_boot); out = {}
    d = {h: b3.unit(S["P0"]["R"][f].mean(0) - S["P0"]["Rx"][f].mean(0)) for h, f in (("A", A), ("B", ~A))}
    rng = np.random.default_rng(2026); null = {h: ps.subspace_dirs(np.r_[S["P0"]["R"][f], S["P0"]["Rx"][f]], n_null, rng) for h, f in (("A", A), ("B", ~A))}
    oth = {"A": "B", "B": "A"}; hm = {"A": A, "B": ~A}
    gap = {m: float(((S["P0"]["R"] - S["P0"]["Rx"])[hm[m]] @ d[oth[m]]).mean()) for m in "AB"}
    out["gap"] = {"measuring_half": gap, "fitting_half": {m: float(((S["P0"]["R"] - S["P0"]["Rx"])[hm[oth[m]]] @ d[oth[m]]).mean()) for m in "AB"}, "cos_fitA_fitB": float(d["A"] @ d["B"])}
    for P in S:
        if P == "P0":
            continue
        out[P] = {}
        for st in ("R", "Rx"):
            raw, gu, br, bg, pc = [], [], [], [], []
            for m in "AB":
                f = hm[m]; s = (S[P][st] - S["P0"][st])[f]; u = d[oth[m]]; p = s @ u; w = W[:, f]
                g = (S["P0"]["R"] - S["P0"]["Rx"])[f] @ u; b = (w @ p) / w.sum(1)
                raw.append(p.mean()); gu.append(p.mean() / gap[m]); br.append(b); bg.append(b / ((w @ g) / w.sum(1)))
                pc.append(ps.pct_within(abs(p.mean()), np.abs(null[oth[m]] @ s.mean(0))))
            out[P][st] = {"raw": float(np.mean(raw)), "raw_ci": b3.ci(np.mean(br, 0)), "gap_units": float(np.mean(gu)), "gap_units_ci": b3.ci(np.mean(bg, 0)), "null_percentile": float(np.mean(pc)),
                          "sign": "toward R (correct)" if np.mean(raw) > 0 else "toward Rx (incorrect)"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(b3.HERE, "results", "correct_direction_v2_llama.json")); ap.add_argument("--fig", default=os.path.join(b3.REPO, "acl/results/fig_correct_direction_v2.pdf"))
    a = ap.parse_args(); t0 = time.time()
    P, st = b3.Problems(), b3.Store(); L = b3.LAYER
    hi = P.items[P.g == 0]; half = P.half[P.g == 0]; ctx = cd.PairCtx(hi)
    for f, (_, te) in enumerate(ctx.folds):
        assert all(P.by[i]["cv_fold"] == f for i in hi[te[te < ctx.n]])
    ids = {k: [f"{i}-R-K{k}" for i in hi] + [f"{i}-Rx-K{k}" for i in hi] for k in (0, 1)}
    row = lambda t: P.rows[t]  # noqa: E731
    cfg2 = json.load(open(os.path.join(b3.REPO, "acl/configs/items_v2.json")))
    uneq = re.findall(r"BM\d{4}", cfg2["checks"]["r_rx_token_counts_equal_ge_95pct"]["detail"]); keep = ~np.isin(hi, uneq)
    res = {"primary": {}, "exploratory": {}}
    X1 = {p: st.get(ids[1], p, L) for p in ALL}
    r = retention(X1["P0"], X1["P1"], ctx)
    met, s16 = cd.layer_metrics(X1["P0"], ctx)
    Sw = [si.oof_scores(X, ctx.folds, ctx.w_swap) for X in (X1["P0"],)][0]
    sht = np.column_stack([cd.oof_apply(X1["P0"], X1["P1"], ctx.folds, [w[j:j + 1] for w in ctx.w_swap]) for j in range(ctx.Y_swap.shape[0])])
    r["shuffled_P0"] = si.mean95(si.col_aurocs(Sw, ctx.Y_swap)); r["shuffled_transfer"] = si.mean95(si.col_aurocs(sht, ctx.Y_swap)); r["status"] = "CONFIRMATORY (PT4)"
    res["primary"]["PT4_P1"] = r
    print("PT4", r, f"{time.time()-t0:.0f}s", flush=True)
    res["exploratory"]["sensitivity_without_unequal_token_pairs"] = dict(retention(X1["P0"], X1["P1"], ctx, keep), excluded=uneq)
    res["exploratory"]["retention_other_prompts"] = {p: retention(X1["P0"], X1[p], ctx) for p in ALL[2:]}
    stated = {k: [row(t)["student_answer"] for t in ids[k]] for k in (0, 1)}
    match = np.array([float(re.search(r"is (-?\d+)\.", row(t)["tutor_note"]).group(1) == row(t)["student_answer"]) for t in ids[1]])
    res["exploratory"]["Kplus_lexical_numbers_match_auroc"] = pu.auroc_fast(match, ctx.y)
    for k, nm in ((1, "Kplus"), (0, "Kminus")):
        tx = st.text(ids[k], "P0")[0]; b = {"text_tfidf": ctx.block(cd.text_scores(tx, ctx.y, ctx.folds)), "digit_features": ctx.block(si.logreg_oof(digit4(stated[k]), ctx.y, ctx.folds))}
        H = st.get(ids[k], "P0"); cur = []
        for l in range(1, 33):
            m, s = cd.layer_metrics(H[:, l], ctx); m["layer"] = l; cur.append(m)
            if l == L:
                head, sh = m, s
        head = dict(head); head["difference_vs"] = {q: cd.diff_ci(ctx, sh, cd.text_scores(tx, ctx.y, ctx.folds) if q == "text_tfidf" else si.logreg_oof(digit4(stated[k]), ctx.y, ctx.folds)) for q in b}
        head["difference_vs"]["data_subspace_p95_auroc"] = b3.diff_vs_null95(sh, si.oof_scores(H[:, L], ctx.folds, ctx.w_data), ctx.y, ctx.boot)
        res["exploratory"][nm] = {"layer16": head, "baselines": b, "by_layer": cur}
        if k == 0:
            rates = {x["item_id"]: int(x["n_correct_v2"]) for x in csv.DictReader(open(os.path.join(b3.REPO, "acl/items/screened_rates_v0_v2.csv")))}
            m = np.array([i in rates for i in hi]); gp = (sh[:ctx.n] - sh[ctx.n:])[m]; nc = np.array([rates[i] for i in hi[m]], float)
            bs = [pu.safe_spearman(gp[j], nc[j]) for j in (np.random.default_rng(0).integers(0, len(gp), (b3.N_BOOT, len(gp))))]
            res["exploratory"][nm]["spearman_gap_vs_screened_solve_count"] = {"rho": pu.safe_spearman(gp, nc), "ci": b3.ci(bs), "n": int(m.sum()), "note": "screened v0 problems only; the 5 replacement problems have no screen yet"}
        print(nm, head["auroc"], head["ci"], head["pairs_correct"], b["text_tfidf"]["auroc"], b["digit_features"]["auroc"], f"{time.time()-t0:.0f}s", flush=True)
    n = ctx.n
    S = {p: {"R": X1[p][:n], "Rx": X1[p][n:]} for p in ALL}
    res["exploratory"]["shift_along_d_corr_Kplus"] = shifts(S, hi, half)
    A, lo = P.half == "A", P.g == 1
    Kp, Km = st.get(P.ids("K+"), "P0", L), st.get(P.ids("K-"), "P0", L); D = Kp - Km; h = P.g == 0
    f = {"d_corr": lambda m: b3.unit(S["P0"]["R"][m[h]].mean(0) - S["P0"]["Rx"][m[h]].mean(0)), "d_int": lambda m: b3.unit(D[m & lo].mean(0) - D[m & h].mean(0)), "d_solve": lambda m: b3.unit(Km[m & h].mean(0) - Km[m & lo].mean(0))}
    res["exploratory"]["cosines_Kplus_layer16"] = {k: b3.split_cos(f["d_corr"](A), f["d_corr"](~A), f[k](A), f[k](~A)) for k in ("d_int", "d_solve")}
    res["checks"] = {"shuffled95_P0_le_0.60": r["shuffled_P0"]["p95"] <= .6, "shuffled95_transfer_le_0.60": r["shuffled_transfer"]["p95"] <= .6}
    res["config"] = b3.config(items="items_v2 (derangement_v2)"); res["notes"] = [__doc__.strip(), "Only primary.PT4_P1 is confirmatory."]
    pu.write_json(res, a.out)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for q, nm, t in ((ax[0], "Kplus", "K+ (tutor holds the key)"), (ax[1], "Kminus", "K- (no key; exploratory)")):
        c = res["exploratory"][nm]["by_layer"]; x = [m["layer"] for m in c]; b = res["exploratory"][nm]["baselines"]
        q.plot(x, [m["auroc"] for m in c], color="#c2571a", lw=2, label="AUROC"); q.plot(x, [m["pairs_correct"] for m in c], color="#1f5fa8", lw=2, label="pairs ordered correctly")
        q.plot(x, [m["data_random_dirs"]["auroc"]["p95"] for m in c], color=".55", ls="--", lw=1, label="data-subspace null 95th pct (AUROC)")
        q.axhline(b["text_tfidf"]["auroc"], color="#2c8a57", ls=":", lw=1.2, label="text AUROC"); q.axhline(b["digit_features"]["auroc"], color="#7b4ba0", ls="-.", lw=1.2, label="digit features AUROC"); q.axvline(16, color=".8", lw=.8)
        q.set_title(t, fontsize=10); q.set_xlabel("layer (16 = pre-registered)"); q.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("R vs Rx (v2), P0"); ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(a.fig)
    if not all(res["checks"].values()):
        raise SystemExit("STOP: shuffled control " + str(res["checks"]))


if __name__ == "__main__":
    main()
