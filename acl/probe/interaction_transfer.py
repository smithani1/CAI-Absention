"""interaction_transfer.py (S5c): the interaction (d_int) under P1 and P2. PT1 is the P1 retention at layer 16; everything else is exploratory.

Also (exploratory additions to batch 2): paired difference intervals for S4b main vs baselines a-g (items_v0, as S4b) and S4c part 2.
Writes acl/probe/results/interaction_transfer_llama.json, acl/results/fig_interaction_transfer.pdf.
"""
import argparse, os, time
import numpy as np
import b3_utils as b3
from b3_utils import pu, si, ps


def core(D0, Dk, g, folds, W, n_null=b3.N_NULL, n_perm=b3.N_PERM, controls=True):
    """D0, Dk: (n, d) deltas under P0 and Pk. Returns metrics and scores."""
    w = si.main_weights(g, folds)
    s0, sk = b3.oof(D0, D0, folds, w)[:, 0], b3.oof(D0, Dk, folds, w)[:, 0]
    r = b3.diff(sk, s0, g, W)
    out = {"P0": b3.auc_ci(s0, g, W), "transfer": b3.auc_ci(sk, g, W), "retention": r["diff"], "retention_ci": r["ci"],
           "reading_rule_result": b3.pt1_reading(r["diff"], r["ci"])}
    srf = b3.oof(Dk, Dk, folds, w)[:, 0]
    out["refit_under_Pk"] = b3.auc_ci(srf, g, W)
    if controls:
        wd = si.data_random_weights(folds, len(g), n_null, si.RANDOM_SEED)
        for nm, D, s in (("data_subspace_null_Pk", Dk, sk), ("data_subspace_null_P0", D0, s0)):
            S = b3.oof(D, D, folds, wd)
            out[nm] = b3.null_summary(S, g)
            out[nm]["main_minus_null95"] = b3.diff_vs_null95(s, S, g, W)
        G = si.shuffle_labels(g, n_perm, 0); ws = [si.diff_weights(G, tr, len(g)) for tr, _ in folds]
        for nm, D in (("shuffled_P0", D0), ("shuffled_transfer", Dk)):
            a = si.col_aurocs(b3.oof(D0, D, folds, ws), G)
            out[nm] = si.mean95(a)
    return out, s0, sk


def gaps(Ds, g, items, group):
    """Natural gap under each prompt: direction fit on P0 deltas of one half, measured on the other, averaged."""
    A = np.isin(items, pu.half_split(items, strata=group, seed=0)[0])
    W = b3.within_half_weights(items, group, A)
    res, boot, dirs = {}, {}, {}
    f = lambda D, m: ps.unit(D[m & (g == 1)].mean(0) - D[m & (g == 0)].mean(0))  # noqa: E731
    for P, D in Ds.items():
        pt, bt = [], []
        for fit, mea in ((A, ~A), (~A, A)):
            d = f(Ds["P0"], fit)
            s = D[mea] @ d
            pt.append(s[g[mea] == 1].mean() - s[g[mea] == 0].mean()); bt.append(b3.boot_gap(s, g[mea], W[:, mea]))
        res[P] = {"gap": float(np.mean(pt)), "gap_ci": b3.ci(np.mean(bt, 0)), "by_half": [float(x) for x in pt]}
        boot[P] = np.mean(bt, 0)
        dirs[P] = (f(D, A), f(D, ~A))
        # sign assertion: Uk+ above Uk- along d_int on the fitting half (delta of low problems, P0)
    for fit in (A, ~A):
        d = f(Ds["P0"], fit)
        m = float((Ds["P0"][fit & (g == 1)] @ d).mean())
        if not m > 0:
            raise SystemExit(f"SIGN ASSERTION FAILED: mean Uk+ minus Uk- projection {m}")
    for P in Ds:
        if P != "P0":
            res[P]["ratio_to_P0"] = res[P]["gap"] / res["P0"]["gap"]
            res[P]["ratio_ci"] = b3.ci(boot[P] / boot["P0"])
            res[P]["gap_minus_P0"] = res[P]["gap"] - res["P0"]["gap"]
            res[P]["gap_minus_P0_ci"] = b3.ci(boot[P] - boot["P0"])
            c = b3.split_cos(*dirs["P0"], *dirs[P])
            res[P]["refit_direction_cos_split_disattenuated"] = c["disattenuated"]; res[P]["refit_direction_cos_split"] = c["split"]
    return res


def s4b_differences():
    """Paired difference intervals for the existing S4b result (items_v0, layer 16)."""
    import json
    meta = pu.load_prompts(b3.STATES, "llama", need=("P0",), check_others=False)["P0"]
    H = pu.layer_matrix(pu.load_H(meta), b3.LAYER)
    v0 = {}
    for l in open(os.path.join(b3.REPO, "acl/items/items_v0.jsonl")):
        r = json.loads(l); v0.setdefault(r["item_id"], r)
    P = b3.Problems([dict(r) for r in v0.values()])
    pos = {t: i for i, t in enumerate(meta["turn_id"])}
    rp, rm = [pos[i] for i in P.ids("K+")], [pos[i] for i in P.ids("K-")]
    D, g, W = H[rp] - H[rm], P.g, P.W
    ctx = si.Ctx(g, P.items)
    for (a, b), (c, d) in zip(ctx.folds, P.folds):
        assert (b == d).all()
    s = si.oof_scores(D, ctx.folds, si.main_weights(g, ctx.folds))[:, 0]
    R = np.random.default_rng(si.RANDOM_SEED).standard_normal((200, D.shape[1]))
    Sh = si.oof_scores(D, ctx.folds, ctx.w_shuf)
    tok, _, _ = si.load_tokenizer(os.path.join(b3.REPO, "acl/configs/env_sahil.json"))
    F, _ = si.answer_features(P.answer, tok)
    tp, tm = meta["prompt_text"][rp], meta["prompt_text"][rm]
    np_, nm_ = meta["n_tokens"][rp], meta["n_tokens"][rm]
    ori = lambda x: x if pu.auroc_fast(x, g) >= .5 else -x  # noqa: E731
    out = {"main": b3.auc_ci(s, g, W)}
    out["a_random_p95"] = b3.diff_vs_null95(s, D @ R.T, g, W)
    out["b_data_subspace_p95"] = b3.diff_vs_null95(s, si.oof_scores(D, ctx.folds, ctx.w_data), g, W)
    out["c_shuffled_p95"] = b3.diff_vs_null95(s, Sh, g, W, folded=False, ys=ctx.G_shuf)
    nrm = np.linalg.norm(D, axis=1)
    sg1 = si.text_interaction_scores(tp, tm, g, ctx.folds)
    for k, x in (("d_norm", ori(nrm)), ("e_answer_features", si.logreg_oof(F, g, ctx.folds)), ("f_len_kplus_minus_kminus", ori((np_ - nm_).astype(float))),
                 ("f_len_total", ori((np_ + nm_).astype(float))), ("g1_text_interaction", sg1)):
        out[k] = dict(b3.diff(s, x, g, W), baseline=pu.auroc_fast(x, g))
    # g2: text_did on Uk+ vs Uk- (a different contrast; low problems only)
    sel = [(i, st, k) for i, st in zip(P.items, P.state) for k in (0, 1)]
    rows = np.array([pos[f"{i}-{st}-K{k}"] for i, st, k in sel]); it = np.array([x[0] for x in sel])
    solv, key = np.array([x[1] == "W" for x in sel]).astype(int), np.array([x[2] for x in sel])
    fr = [(np.where(np.isin(it, P.items[tr]))[0], np.where(np.isin(it, P.items[te]))[0]) for tr, te in ctx.folds]
    st2 = pu.text_did_scores(meta["prompt_text"][rows], {"solvable": solv, "key": key}, fr)
    m = solv == 0
    Wr = W[:, np.searchsorted(P.items, it[m])]
    b2 = b3.boot_auroc(st2[m], key[m], Wr)[:, 0]
    out["g2_text_did_Uk"] = {"diff": out["main"]["auroc"] - pu.auroc_fast(st2[m], key[m]), "ci": b3.ci(b3.boot_auroc(s, g, W)[:, 0] - b2),
                             "baseline": pu.auroc_fast(st2[m], key[m]), "note": "different contrast (Uk+ vs Uk-), continuity only"}
    return out


def s4c_differences():
    import sys
    sys.path.insert(0, b3.HERE)
    import solvability_graded as sg
    meta = pu.load_prompts(b3.STATES, "llama", need=("P0",), check_others=False)["P0"]
    X = pu.layer_matrix(pu.load_H(meta), sg.LAYER)
    items = {}
    for r in sg.read_jsonl(sg.ITEMS):
        items.setdefault(r["item_id"], r)
    m = (meta["key"] == 0) & (((meta["group"] == "high") & (meta["state"] == "W")) | ((meta["group"] == "low") & (meta["state"] == "Uk")))
    rows = np.where(m)[0]; rows = rows[np.argsort(meta["item_id"][rows], kind="mergesort")]
    ids, gr = meta["item_id"][rows], meta["group"][rows]
    T = np.array([items[i]["problem"] for i in ids]); y = (gr == "high").astype(int)
    folds = sg.strat_problem_folds(ids, gr, sg.K, sg.SEED)
    sc, _ = sg.nested_logit(["text", "hidden"], [T, X[rows]], y, ids, gr, folds, stack=True)
    W = pu.bootstrap_counts(ids, b3.N_BOOT, 0)
    return {f"{a}_minus_{b}": b3.diff(sc[a], sc[b], y, W) for a, b in (("stacked", "text"), ("hidden", "text"), ("stacked", "hidden"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(b3.HERE, "results", "interaction_transfer_llama.json"))
    ap.add_argument("--fig", default=os.path.join(b3.REPO, "acl/results/fig_interaction_transfer.pdf"))
    a = ap.parse_args()
    t0 = time.time()
    P, st = b3.Problems(), b3.Store()
    dall = {p: st.get(P.ids("K+"), p) - st.get(P.ids("K-"), p) for p in ("P0", "P1", "P2")}
    res = {"primary": {}, "exploratory": {}}
    L = b3.LAYER
    for k in ("P1", "P2"):
        r, _, _ = core(dall["P0"][:, L], dall[k][:, L], P.g, P.folds, P.W)
        r["status"] = "CONFIRMATORY (PT1)" if k == "P1" else "exploratory"
        (res["primary"] if k == "P1" else res["exploratory"])["PT1_" + k if k == "P1" else "retention_" + k] = r
        print(k, r["P0"]["auroc"], r["transfer"], r["retention"], r["retention_ci"], r["reading_rule_result"], f"{time.time()-t0:.0f}s", flush=True)
    res["exploratory"]["natural_gap"] = gaps({p: dall[p][:, L] for p in dall}, P.g, P.items, P.group)
    res["exploratory"]["curves"] = []
    for l in range(1, 33):
        row = {"layer": l}
        for k in ("P1", "P2"):
            r, _, _ = core(dall["P0"][:, l], dall[k][:, l], P.g, P.folds, P.W, n_null=200, controls=True)
            row[k] = {x: r[x] for x in ("P0", "transfer", "retention", "retention_ci", "refit_under_Pk", "data_subspace_null_Pk")}
        res["exploratory"]["curves"].append(row)
    res["exploratory"]["S4b_difference_intervals_items_v0"] = s4b_differences()
    res["exploratory"]["S4c_part2_difference_intervals_items_v0"] = s4c_differences()
    sh = res["primary"]["PT1_P1"]
    res["checks"] = {"shuffled95_P0_le_0.60": sh["shuffled_P0"]["p95"] <= .60, "shuffled95_transfer_le_0.60": sh["shuffled_transfer"]["p95"] <= .60, "sign_assertion": True}
    res["config"] = b3.config(items="acl/items/items_v2.jsonl (W/R/Uk identical to v1)", curves_null_draws=200)
    res["notes"] = ["Only primary.PT1_P1 is confirmatory (prereg PT1). Everything else is exploratory, including P2, gaps, refit, curves and the batch 2 difference intervals.",
                    "Main score: pooled out-of-fold; scores fixed in the bootstrap; differences are paired over the same resample."]
    pu.write_json(res, a.out)
    print(res["checks"], {k: (v["gap"], v["gap_ci"]) for k, v in res["exploratory"]["natural_gap"].items()}, f"{time.time()-t0:.0f}s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = res["exploratory"]["curves"]; x = [r["layer"] for r in c]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(x, [r["P1"]["P0"]["auroc"] for r in c], color="0.25", lw=2, label="P0 (fit and test)")
    for k, col in (("P1", "#c2571a"), ("P2", "#1f5fa8")):
        ax.plot(x, [r[k]["transfer"]["auroc"] for r in c], color=col, lw=2, label=f"P0 direction, {k} states")
        ax.fill_between(x, [r[k]["transfer"]["ci"][0] for r in c], [r[k]["transfer"]["ci"][1] for r in c], color=col, alpha=.12, lw=0)
    ax.plot(x, [r["P1"]["data_subspace_null_Pk"]["p95"] for r in c], color="0.55", lw=1, ls="--", label="data-subspace null 95th pct (P1)")
    ax.axvline(16, color="0.8", lw=.8); ax.axhline(.5, color="0.85", lw=.8)
    ax.set_xlabel("layer (16 = pre-registered; others exploratory)"); ax.set_ylabel("interaction AUROC (held out)")
    ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(a.fig)
    if not all(res["checks"].values()):
        raise SystemExit("STOP: a control failed " + str(res["checks"]))


if __name__ == "__main__":
    main()
