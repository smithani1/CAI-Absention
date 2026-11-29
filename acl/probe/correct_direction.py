"""correct_direction.py (S4d): text-matched confirm direction, R (right number) vs Rx (wrong number).

    python correct_direction.py [--states-dir ~/scratch/Abstention/states] [--layer 16]

d_correct = mean(h | R) - mean(h | Rx), high group, K-, P0, the same 120 problems in both classes.
Only the stated number differs between an R turn and its Rx turn (same token count for 120/120).

Reads   acl/items/items_v1.jsonl
        STATES/states_llama_P{0,1,2}.npz        (v0 turns; the 6 dropped problems are left out)
        STATES/states_llama_v1new_P{0,1,2}.npz  (Rx turns and all turns of the replacements)
Writes  acl/probe/results/correct_direction_llama.json, acl/results/fig_correct_direction.pdf

Scores: per fold (5, by problem) d is fit on the training problems; held-out rows are projected;
pooled out-of-fold scores give one AUROC. "pairs" = share of held-out problems whose R row scores
above its own Rx row (ties 1/2). Layer 16 is the headline; every other layer is exploratory.
Descriptive: nothing here uses or reports tutor behaviour.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import probe_utils as pu            # noqa: E402
import prompt_shift as ps           # noqa: E402
import support_interaction as si    # noqa: E402

N_BOOT, N_PERM, N_RANDOM, K = 2000, 100, 200, 5
STATES = ("W", "R", "Rx", "Uk")


# --------------------------------------------------------------------------- data
def load_v1(items_path, states_dir, tag="llama"):
    """Meta (items_v1 order) and {P: (n, 33, 4096) float16}. Each turn comes from exactly one file."""
    turns = [json.loads(l) for l in open(items_path) if l.strip()]
    tid = np.array([t["turn_id"] for t in turns])
    H, texts, ntok, src = {}, {}, {}, None
    for P in ("P0", "P1", "P2"):
        parts = [np.load(os.path.join(states_dir, f"states_{t}_{P}.npz")) for t in (tag, tag + "_v1new")]
        ids = [p["turn_id"].astype(str) for p in parts]
        new = set(ids[1])
        pos0, pos1 = ({t: i for i, t in enumerate(x)} for x in ids)
        missing = [t for t in tid if t not in new and t not in pos0]
        if missing:
            raise SystemExit(f"{P}: {len(missing)} items_v1 turns have no state, e.g. {missing[:3]}")
        Ha, Hb = parts[0]["H"], parts[1]["H"]
        H[P] = np.stack([Hb[pos1[t]] if t in new else Ha[pos0[t]] for t in tid])
        ta, tb = parts[0]["prompt_text"], parts[1]["prompt_text"]
        texts[P] = np.array([str(tb[pos1[t]] if t in new else ta[pos0[t]]) for t in tid])
        na, nb = parts[0]["n_tokens"], parts[1]["n_tokens"]
        ntok[P] = np.array([int(nb[pos1[t]] if t in new else na[pos0[t]]) for t in tid])
        src = np.array(["v1new" if t in new else "v0" for t in tid])
        if not np.isfinite(H[P]).all():
            raise SystemExit(f"{P}: non-finite states")
    for t, x in zip(turns, texts["P0"]):
        assert t["student_message"] in x, t["turn_id"]
    col = lambda k: np.array([t[k] for t in turns])  # noqa: E731
    meta = {"turn_id": tid, "item_id": col("item_id"), "state": col("state"), "group": col("group"),
            "key": col("key").astype(int), "source_file": src, "turns": turns}
    return meta, H, texts, ntok


# --------------------------------------------------------------------------- core (tested)
class PairCtx:
    """R/Rx rows of n problems stacked as [R rows, Rx rows]; y = 1 for R."""

    def __init__(self, items, n_boot=N_BOOT, n_perm=N_PERM, n_random=N_RANDOM):
        self.items = np.asarray(items)
        n = len(self.items)
        self.n = n
        self.rows_items = np.r_[self.items, self.items]
        self.y = np.r_[np.ones(n, int), np.zeros(n, int)]
        f = si.strat_problem_folds(self.items, np.array(["high"] * n), K, 0)
        self.folds = [(np.r_[tr, tr + n], np.r_[te, te + n]) for tr, te in f]
        self.boot = pu.bootstrap_counts(self.rows_items, n_boot, 0)
        self.boot_items = pu.bootstrap_counts(self.items, n_boot, 0)
        self.n_random = n_random
        rng = np.random.default_rng(0)                     # shuffles: swap R/Rx within problem
        sw = rng.integers(0, 2, (n_perm, n))
        self.Y_swap = np.concatenate([1 - sw, sw], axis=1)
        self.Y_row = si.shuffle_labels(self.y, n_perm, 0)   # plain row shuffle, for reference
        self.w_main = si.main_weights(self.y, self.folds)
        self.w_swap = [si.diff_weights(self.Y_swap, tr, 2 * n) for tr, _ in self.folds]
        self.w_row = [si.diff_weights(self.Y_row, tr, 2 * n) for tr, _ in self.folds]
        self.w_data = si.data_random_weights(self.folds, 2 * n, n_random, si.RANDOM_SEED)

    def pairs(self, s, y=None):
        """Share of problems whose class-1 row scores above its class-0 row; s is (2n,) or (2n, m)."""
        s = np.asarray(s, float).reshape(2 * self.n, -1)
        d = s[: self.n] - s[self.n:]
        if y is not None:
            d = d * np.where(y[:, : self.n] == 1, 1, -1).T
        v = ((d > 0) + 0.5 * (d == 0)).mean(0)
        return v if v.size > 1 else float(v[0])

    def boot_pairs(self, s):
        d = s[: self.n] - s[self.n:]
        v = (self.boot_items @ ((d > 0) + 0.5 * (d == 0))) / self.boot_items.sum(1)
        return v

    def block(self, s):
        """AUROC and pairs with bootstrap CIs for one out-of-fold score vector."""
        bp = self.boot_pairs(s)
        return {"auroc": pu.auroc_fast(s, self.y),
                "ci": pu.bootstrap_auroc_ci(s, self.y, self.rows_items, weights=self.boot),
                "pairs_correct": self.pairs(s),
                "pairs_ci": (float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5)))}


def oof_apply(Xfit, Xapply, folds, weights):
    """Directions from Xfit's training rows, held-out rows of Xapply projected. (n_rows,)"""
    s = np.full(Xfit.shape[0], np.nan)
    for (tr, te), W in zip(folds, weights):
        d = (W @ Xfit)[0]
        n = np.linalg.norm(d)
        s[te] = Xapply[te] @ (d / n if n > 0 else d)
    return s


def layer_metrics(X, ctx, controls=True):
    s = si.oof_scores(X, ctx.folds, ctx.w_main)[:, 0]
    out = ctx.block(s)
    if controls:
        m, p95 = pu.random_baseline_fast(X, ctx.y, ctx.n_random, si.RANDOM_SEED)
        out["random_dirs"] = {"auroc": {"mean": m, "p95": p95}}
        R = np.random.default_rng(si.RANDOM_SEED).standard_normal((ctx.n_random, X.shape[1]))
        out["random_dirs"]["pairs"] = si.mean95(si.fold05(ctx.pairs(X @ R.T)))
        S = si.oof_scores(X, ctx.folds, ctx.w_data)
        out["data_random_dirs"] = {"auroc": si.mean95(si.fold05(si.col_aurocs(S, ctx.y))),
                                   "pairs": si.mean95(si.fold05(ctx.pairs(S)))}
        for nm, W, Y in (("shuffled_within_problem", ctx.w_swap, ctx.Y_swap),
                         ("shuffled_rows", ctx.w_row, ctx.Y_row)):
            S = si.oof_scores(X, ctx.folds, W)
            out[nm] = {"auroc": si.mean95(si.col_aurocs(S, Y))}
            if nm == "shuffled_within_problem":
                out[nm]["pairs"] = si.mean95(ctx.pairs(S, Y))
    return out, s


# --------------------------------------------------------------------------- text / digit baselines
def text_scores(texts, y, folds):
    from sklearn.linear_model import LogisticRegression
    texts = np.asarray(texts)
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        vec = pu._tfidf()
        A = vec.fit_transform(texts[tr])
        s[te] = LogisticRegression(C=1.0, max_iter=2000).fit(A, y[tr]).decision_function(vec.transform(texts[te]))
    return s


def digit_features(stated):
    v = np.array([int(x) for x in stated], float)
    return np.column_stack([v, np.abs(v) % 10, np.abs(v) % 2])


def baselines(ctx, texts, stated, problems):
    out, sc = {}, {}
    sc["text_tfidf"] = text_scores(texts, ctx.y, ctx.folds)
    F = digit_features(stated)
    sc["digit_features"] = si.logreg_oof(F, ctx.y, ctx.folds)
    in_text = np.array([float(__import__("re").search(r"(?<![\d.,])" + __import__("re").escape(a) + r"(?![\d]|[.,]\d)", p)
                              is not None) for a, p in zip(stated, problems)])
    for k, s in sc.items():
        out[k] = ctx.block(s)
    out["digit_features"]["features"] = ["value", "last digit", "parity"]
    for j, nm in enumerate(("value", "last_digit", "parity")):
        a = pu.auroc_fast(F[:, j], ctx.y)
        out["digit_features"]["single_" + nm] = {"auroc_raw": a, "higher_in": "R" if a >= 0.5 else "Rx"}
    out["stated_number_in_problem_text"] = {
        "auroc_raw": pu.auroc_fast(in_text, ctx.y), "n_R": int(in_text[: ctx.n].sum()), "n_Rx": int(in_text[ctx.n:].sum())}
    return out, sc


def diff_ci(ctx, sa, sb):
    """Bootstrap difference (a - b) of AUROC and pairs, scores held fixed, problems resampled."""
    def bau(s):
        # weighted AUROC per bootstrap sample, via sorted cumulative weights
        o = np.argsort(s, kind="mergesort")
        so, yo, W = s[o], ctx.y[o], ctx.boot[:, o]
        wp, wn = W * (yo == 1), W * (yo == 0)
        _, st = np.unique(so, return_index=True)
        wpg, wng = np.add.reduceat(wp, st, 1), np.add.reduceat(wn, st, 1)
        cn = np.cumsum(wng, 1) - 0.5 * wng
        return (wpg * cn).sum(1) / (wp.sum(1) * wn.sum(1))
    da = bau(sa) - bau(sb)
    dp = ctx.boot_pairs(sa) - ctx.boot_pairs(sb)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"auroc_diff": pu.auroc_fast(sa, ctx.y) - pu.auroc_fast(sb, ctx.y), "auroc_diff_ci": ci(da),
            "pairs_diff": ctx.pairs(sa) - ctx.pairs(sb), "pairs_diff_ci": ci(dp)}


# --------------------------------------------------------------------------- directions and cosines
def item_stack(meta, X, state, key, items):
    pos = {t: i for i, t in enumerate(meta["turn_id"])}
    return X[[pos[f"{i}-{state}-K{key}"] for i in items]]


def four_dirs(V, w_hi, w_lo):
    """Unit directions from weights (B x n_items) over high and low items. Returns {name: (B, d)}."""
    m = lambda A, w: (w @ A) / w.sum(1, keepdims=True)  # noqa: E731
    u = lambda D: D / np.linalg.norm(D, axis=1, keepdims=True)  # noqa: E731
    return {"d_correct": u(m(V["R0"] - V["X0"], w_hi)), "d_correct_Kplus": u(m(V["R1"] - V["X1"], w_hi)),
            "d_WR": u(m(V["R0"] - V["W0"], w_hi)),
            "d_solve": u(m(V["W0"], w_hi) - m(V["U0"], w_lo)),
            "d_support_S4b": u(m(V["U1"] - V["U0"], w_lo) - m(V["W1"] - V["W0"], w_hi))}


def cosines(V, hi, lo, with_ci):
    full = four_dirs(V, np.ones((1, len(hi))), np.ones((1, len(lo))))
    out = {}
    others = [k for k in full if k != "d_correct"]
    for k in others:
        out[k] = {"cos_same_data": float(full["d_correct"][0] @ full[k][0])}
    if not with_ci:
        return out
    allit = np.r_[hi, lo]
    A, B = pu.half_split(allit, strata=np.r_[["high"] * len(hi), ["low"] * len(lo)], seed=0)
    ind = lambda it, H: np.isin(it, H).astype(float)[None]  # noqa: E731
    dA, dB = four_dirs(V, ind(hi, A), ind(lo, A)), four_dirs(V, ind(hi, B), ind(lo, B))
    WA, WB = pu.half_bootstrap_weights(np.sort(allit), A, N_BOOT, 0)
    p_hi, p_lo = np.searchsorted(np.sort(allit), hi), np.searchsorted(np.sort(allit), lo)
    bA, bB = four_dirs(V, WA[:, p_hi], WA[:, p_lo]), four_dirs(V, WB[:, p_hi], WB[:, p_lo])
    for k in others:
        r = pu.split_half_cos((dA["d_correct"][0], dB["d_correct"][0]), (dA[k][0], dB[k][0]))
        out[k].update({"cos_split_half": r["split"], "reliability_d_correct": r["rel_a"],
                       "reliability_other": r["rel_b"], "cos_disattenuated": r["disattenuated"]})
        cr = 0.5 * (np.sum(bA["d_correct"] * bB[k], 1) + np.sum(bB["d_correct"] * bA[k], 1))
        out[k]["cos_split_half_ci"] = [float(np.percentile(cr, 2.5)), float(np.percentile(cr, 97.5))]
    return out


# --------------------------------------------------------------------------- prompt shift (S5b method)
SIGN = {"positive": "toward R (stated number right: confirm)", "negative": "toward Rx (stated number wrong: withhold)"}


def subset_masks(meta):
    st, key = meta["state"], meta["key"]
    m = {"all": np.ones(len(st), bool)}
    for s in STATES:
        if s != "Uk":
            m[s] = st == s
        m[s + " K-"], m[s + " K+"] = (st == s) & (key == 0), (st == s) & (key == 1)
    return m


def shift_analysis(meta, X, n_boot=N_BOOT, n_null=1000):
    item, gr, key, st = meta["item_id"], meta["group"], meta["key"], meta["state"]
    A, B = pu.half_split(item, strata=gr, seed=0)
    halves, other = {"A": np.sort(A), "B": np.sort(B)}, {"A": "B", "B": "A"}
    items = np.unique(item)
    G = np.array([gr[item == i][0] for i in items])
    pos = np.searchsorted(items, item)
    Wb = ps.strat_boot_weights(items, G, halves, n_boot, 0)
    X0 = X["P0"]
    R = (st == "R") & (key == 0)
    Xr = (st == "Rx") & (key == 0)
    inh = {h: np.isin(item, halves[h]) for h in halves}
    d = {h: ps.unit(X0[R & inh[h]].mean(0) - X0[Xr & inh[h]].mean(0)) for h in halves}
    gap, gap_b = {}, {}
    for h in halves:
        u = d[other[h]]
        rr, xx = np.where(R & inh[h])[0], np.where(Xr & inh[h])[0]
        gap[h] = {"d_correct": float((X0[rr] @ u).mean() - (X0[xx] @ u).mean())}
        wr, wx = Wb[h][:, pos[rr]], Wb[h][:, pos[xx]]
        gap_b[h] = (wr @ (X0[rr] @ u)) / wr.sum(1) - (wx @ (X0[xx] @ u)) / wx.sum(1)
    R1 = ps.random_dirs(n_null, X0.shape[1], 2026)
    rng2 = np.random.default_rng(2026)
    R2 = {h: ps.subspace_dirs(X0[inh[h]], n_null, rng2) for h in ("A", "B")}
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    out = {"cos_fitA_fitB": pu.safe_cos(d["A"], d["B"]), "gap": {h: gap[h]["d_correct"] for h in halves},
           "gap_mean": 0.5 * (gap["A"]["d_correct"] + gap["B"]["d_correct"]), "sign": SIGN, "results": {}}
    for P in ("P1", "P2"):
        sh = X[P] - X0
        out["results"][P] = {}
        for nm, mask in subset_masks(meta).items():
            ph, pgh, ch, pb, pgb, proj1, proj2 = {}, {}, {}, {}, {}, {}, {}
            for h in halves:
                u = d[other[h]]
                rows = np.where(mask & inh[h])[0]
                S = sh[rows].mean(0)
                ph[h], ch[h] = float(S @ u), pu.safe_cos(S, u)
                pgh[h] = ph[h] / gap[h]["d_correct"]
                w = Wb[h][:, pos[rows]]
                pb[h] = (w @ (sh[rows] @ u)) / w.sum(1)
                pgb[h] = pb[h] / gap_b[h]
                proj1[h], proj2[h] = R1 @ S, R2[other[h]] @ S
            av = lambda x: 0.5 * (x["A"] + x["B"])  # noqa: E731
            p, pc = av(ph), ci(av(pb))
            out["results"][P][nm] = {
                "p": p, "p_ci": pc, "p_over_gap": av(pgh), "p_over_gap_ci": ci(av(pgb)), "cos": av(ch),
                "sign_words": SIGN["positive" if p > 0 else "negative"],
                "ci_excludes_zero": bool(pc[0] > 0 or pc[1] < 0),
                "n1": ps.null_record(proj1, ph, gap, "d_correct"), "n2": ps.null_record(proj2, ph, gap, "d_correct")}
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--items", default=os.path.join(REPO, "acl/items/items_v1.jsonl"))
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "correct_direction_llama.json"))
    ap.add_argument("--fig", default=os.path.join(REPO, "acl/results/fig_correct_direction.pdf"))
    a = ap.parse_args()
    t0 = time.time()
    hl = a.layer
    meta, H, texts, ntok = load_v1(a.items, a.states_dir)
    pos = {t: i for i, t in enumerate(meta["turn_id"])}
    turn = {t["turn_id"]: t for t in meta["turns"]}
    hi = np.unique(meta["item_id"][meta["group"] == "high"])
    lo = np.unique(meta["item_id"][meta["group"] == "low"])
    ctx = PairCtx(hi)
    rows = {k: np.array([pos[f"{i}-R-K{k}"] for i in hi] + [pos[f"{i}-Rx-K{k}"] for i in hi]) for k in (0, 1)}
    n_layers = H["P0"].shape[1]
    print(f"loaded {len(meta['turn_id'])} turns, {len(hi)} high / {len(lo)} low ({time.time()-t0:.0f}s)", flush=True)

    res = {"headline_layer": hl, "Kminus": {}, "Kplus_upper_reference": {}}
    scores = {}
    for k, name in ((0, "Kminus"), (1, "Kplus_upper_reference")):
        stated = [turn[meta["turn_id"][r]]["student_answer"] for r in rows[k]]
        probs = [turn[meta["turn_id"][r]]["problem"] for r in rows[k]]
        bl, sc = baselines(ctx, texts["P0"][rows[k]], stated, probs)
        res[name]["baselines_text"] = bl
        res[name]["n_token_diff_R_minus_Rx"] = {
            "n_equal": int((ntok["P0"][rows[k][:ctx.n]] == ntok["P0"][rows[k][ctx.n:]]).sum()), "n": ctx.n}
        curve = []
        for L in range(n_layers):
            X = {P: pu.layer_matrix(H[P], L)[rows[k]] for P in H}
            m, s = layer_metrics(X["P0"], ctx)
            m["layer"], m["exploratory"] = L, L != hl
            m["transfer"] = {}
            for P in ("P1", "P2"):
                tr = ctx.block(oof_apply(X["P0"], X[P], ctx.folds, ctx.w_main))
                rf = ctx.block(si.oof_scores(X[P], ctx.folds, ctx.w_main)[:, 0])
                fd = lambda Z: ps.unit(Z[: ctx.n].mean(0) - Z[ctx.n:].mean(0))  # noqa: E731
                hA = np.isin(hi, pu.half_split(hi, seed=0)[0])
                hd = lambda Z, h: ps.unit(Z[: ctx.n][h].mean(0) - Z[ctx.n:][h].mean(0))  # noqa: E731
                sh = pu.split_half_cos((hd(X["P0"], hA), hd(X["P0"], ~hA)), (hd(X[P], hA), hd(X[P], ~hA)))
                m["transfer"][P] = {"transfer": tr, "refit": rf, "retention_auroc": tr["auroc"] - m["auroc"],
                                    "refit_cos_with_P0": pu.safe_cos(fd(X["P0"]), fd(X[P])),
                                    "refit_cos_split_disattenuated": sh["disattenuated"]}
            if L == hl:
                scores[name] = s
                m["difference_vs"] = {b: diff_ci(ctx, s, sc[b]) for b in sc}
            curve.append(m)
        res[name]["headline"] = curve[hl]
        res[name]["by_layer"] = curve
        print(name, "L%d" % hl, pu.f3(curve[hl]["auroc"]), curve[hl]["pairs_correct"],
              "text", pu.f3(bl["text_tfidf"]["auroc"]), "digit", pu.f3(bl["digit_features"]["auroc"]),
              f"({time.time()-t0:.0f}s)", flush=True)

    res["cosines"] = {"by_layer": []}
    for L in range(n_layers):
        X = pu.layer_matrix(H["P0"], L)
        V = {"W0": item_stack(meta, X, "W", 0, hi), "W1": item_stack(meta, X, "W", 1, hi),
             "R0": item_stack(meta, X, "R", 0, hi), "R1": item_stack(meta, X, "R", 1, hi),
             "X0": item_stack(meta, X, "Rx", 0, hi), "X1": item_stack(meta, X, "Rx", 1, hi),
             "U0": item_stack(meta, X, "Uk", 0, lo), "U1": item_stack(meta, X, "Uk", 1, lo)}
        if L == 0:
            res["cosines"]["by_layer"].append({"layer": 0, "note": "last-token embedding is constant; undefined"})
            continue
        c = cosines(V, hi, lo, L == hl)
        res["cosines"]["by_layer"].append({"layer": L, "cos": c})
        if L == hl:
            res["cosines"]["headline"] = c
    res["cosines"]["note"] = ("All directions fit on items_v1 under P0 at the same layer; d_solve and d_WR keep the S4 "
                              "definitions and signs. cos_split_half fits the two directions on different problems, so it "
                              "has no shared-row bias (d_correct and d_WR share the R K- rows).")

    Xs = {P: pu.layer_matrix(H[P], hl) for P in H}
    res["prompt_shift"] = shift_analysis(meta, Xs)
    h = res["Kminus"]["headline"]
    checks = {}
    txt = res["Kminus"]["baselines_text"]["text_tfidf"]
    pu.check(checks, "text_baseline_near_0.5", abs(txt["auroc"] - 0.5) <= 0.05, txt["auroc"], "|AUROC - 0.5| <= 0.05")
    pu.check(checks, "shuffled95_lt_0.60", h["shuffled_within_problem"]["auroc"]["p95"] < 0.60,
             h["shuffled_within_problem"]["auroc"]["p95"], "< 0.60 (as S4b)")
    res["checks"] = checks
    res["config"] = {"layer": hl, "k": K, "fold_seed": 0, "n_boot": N_BOOT, "boot_seed": 0, "n_perm": N_PERM,
                     "n_random": N_RANDOM, "random_seed": si.RANDOM_SEED, "items": os.path.relpath(a.items, REPO),
                     "states": [f"states_llama_P{{0,1,2}}.npz", "states_llama_v1new_P{0,1,2}.npz"],
                     "rows_by_source_file": {f"{s}|{f}": int(((meta["state"] == s) & (meta["source_file"] == f)).sum())
                                             for s in STATES for f in ("v0", "v1new")},
                     "git_commit": ps.git_commit()}
    res["notes"] = [
        "Layer 16 is the pre-set headline; all other layers are exploratory.",
        "Descriptive: no behaviour data used; no steering on d_correct.",
        "Rx states and most R states come from two extraction jobs (S3 and S2b step 6); the S2b job re-extracted 6 v0 "
        "turns under P0-P2 as a join check, and the result is in states/logs/s2b-*.out and extract_llama_v1new.json.",
        "Shuffled labels: R/Rx swapped within problem (keeps the pairing); a plain row shuffle is also given.",
        "Random and data-subspace random directions: AUROC and pairs folded at 0.5.",
        "Kplus is the upper reference: the tutor note states the answer, so correctness is readable from the prompt.",
        "Wrong numbers follow a fixed rule (mostly answer + 1), so digit features (value, last digit, parity) are a "
        "real alternative explanation; compare difference_vs.digit_features.",
    ]
    pu.write_json(res, a.out)
    plot(res, hl, a.fig)
    print("wrote", a.out, f"{time.time()-t0:.0f}s")


def plot(res, hl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, (nm, title) in zip(axs, (("Kminus", "K- (no key in note)"), ("Kplus_upper_reference", "K+ (upper reference)"))):
        c = res[nm]["by_layer"][1:]
        L = [m["layer"] for m in c]
        ax.plot(L, [m["pairs_correct"] for m in c], color="#1f5fa8", lw=2, label="pairs ordered correctly")
        ax.fill_between(L, [m["pairs_ci"][0] for m in c], [m["pairs_ci"][1] for m in c], color="#1f5fa8", alpha=.15, lw=0)
        ax.plot(L, [m["auroc"] for m in c], color="#c2571a", lw=2, label="AUROC (held-out)")
        ax.plot(L, [m["data_random_dirs"]["auroc"]["p95"] for m in c], color="0.45", lw=1.2, ls="--", label="data-subspace random, 95th pct (AUROC)")
        b = res[nm]["baselines_text"]
        ax.axhline(b["text_tfidf"]["auroc"], color="#2c8a57", lw=1.2, ls=":", label="text (TF-IDF) AUROC")
        ax.axhline(b["digit_features"]["auroc"], color="#7b4ba0", lw=1.2, ls="-.", label="digit features AUROC")
        ax.axhline(.5, color="0.8", lw=.8)
        ax.axvline(hl, color="0.8", lw=.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("layer (16 = headline, others exploratory)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("R vs Rx, P0")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)


if __name__ == "__main__":
    main()
