"""prompt_shift.py (S5b): does the hint-only prompt shift states along the P0 directions?

    python prompt_shift.py --model llama --states-dir STATES --out-dir OUT [--fig-dir acl/results]
                           [--layer 16] [--quick]

Reads   STATES/states_{model}_P{0,1,2}.npz
Writes  OUT/results/prompt_shift_alignment_{model}.json
        FIG_DIR/fig_prompt_shift_alignment.pdf

DESCRIPTIVE ONLY. This measures where the mean hidden-state shift P0 -> Pk points. It says
nothing about whether that shift causes any tutor behaviour.

Definitions (layer 16 only):
  Halves A, B = pu.half_split(item_id, strata=group, seed=0). Each direction is fit under P0 on
  one half (plain unit diff-means, row selections of pu.build_contrasts), and the shift is
  measured on the other half. Every reported number is the average of (fit A, measure B) and
  (fit B, measure A).
  Directions:
    d_support_S4b  unit(mean delta | low - mean delta | high), delta_i = h(i, K+) - h(i, K-)
                   per problem (W turns for high, Uk turns for low).
    d_solve        W K- (high) minus Uk K- (low)
    d_WR           R K- minus W K- (high)
    d_key_high     W K+ minus W K- (high)
  shift_t = h_Pk(t) - h_P0(t) for every turn t of the measure half; S = mean over turns
  (overall, and per state subset). p = S . d; cos(S, d).
  gap = mean P0 projection of the positive class minus the negative class, on the measure half
  (for d_support_S4b: mean(delta . d | low) - mean(delta . d | high)). p / gap.
  Bootstrap: 2,000 resamples of problems (seed 0), stratified by group, within each half,
  directions held fixed; gap and S both recomputed on the resample.
  Nulls (|S . r|, same two-half averaging as p):
    n1  1,000 random unit directions (seed 2026), the same r for both halves.
    n2  1,000 data-subspace directions (seed 2026): unit difference of means between two
        random balanced halves of the P0 states of the fit half's turns (360 rows).
"""
import argparse
import os
import subprocess
import time

import numpy as np

import probe_utils as pu

DIRS = ("d_support_S4b", "d_solve", "d_WR", "d_key_high")
FROM_CONTRAST = {"d_solve": "d_solve", "d_WR": "d_WR", "d_key_high": "d_key_high"}

SIGN = {
    "d_support_S4b": {"positive": "toward support", "negative": "toward no support",
                      "meaning": "positive = toward the side the K+ note pushes unsolvable (low) problems to, "
                                 "relative to solvable (high) ones"},
    "d_solve": {"positive": "toward solvable (W K-, high)", "negative": "toward unsolvable (Uk K-, low)",
                "meaning": "positive = toward solvable W K- states"},
    "d_WR": {"positive": "toward R (confirm)", "negative": "toward W (withhold)",
             "meaning": "positive = toward R K- ('confirm'), negative = toward W K- ('withhold')"},
    "d_key_high": {"positive": "toward K+ (key present)", "negative": "toward K- (no key)",
                   "meaning": "positive = toward W K+ (verified answer in the note)"},
}
DEF = {
    "d_support_S4b": "unit(mean delta | low - mean delta | high), delta_i = h(i,K+) - h(i,K-); "
                     "W turns for high, Uk turns for low",
    "d_solve": "unit(mean W K- (high) - mean Uk K- (low))",
    "d_WR": "unit(mean R K- (high) - mean W K- (high))",
    "d_key_high": "unit(mean W K+ (high) - mean W K- (high))",
}
SUBSETS = ("all", "W", "R", "Uk-", "Uk+", "W K-", "W K+", "R K-", "R K+")
FIG_SUBSETS = ("all", "W", "R", "Uk-", "Uk+")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama")
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="200 bootstrap samples, 200 null directions")
    return ap.parse_args()


def subset_masks(meta):
    st, key = meta["state"], meta["key"]
    m = {"all": np.ones(len(st), bool), "W": st == "W", "R": st == "R",
         "Uk-": (st == "Uk") & (key == 0), "Uk+": (st == "Uk") & (key == 1)}
    for s in ("W", "R"):
        m[s + " K-"] = (st == s) & (key == 0)
        m[s + " K+"] = (st == s) & (key == 1)
    return m


def problem_deltas(meta, X0):
    """delta_i = h(i,K+) - h(i,K-) per problem (W for high, Uk for low). Returns items, groups, deltas."""
    st, key, item, gr = meta["state"], meta["key"], meta["item_id"], meta["group"]
    items = np.unique(item)
    D = np.zeros((len(items), X0.shape[1]))
    G = np.empty(len(items), dtype=object)
    for j, it in enumerate(items):
        g = gr[item == it][0]
        s = "W" if g == "high" else "Uk"
        kp = np.where((item == it) & (st == s) & (key == 1))[0]
        km = np.where((item == it) & (st == s) & (key == 0))[0]
        if len(kp) != 1 or len(km) != 1:
            raise pu.ContractError("problem %s: expected one %s K+ and one %s K- row" % (it, s, s))
        D[j] = X0[kp[0]] - X0[km[0]]
        G[j] = g
    return items, G.astype(str), D


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def fit_directions(meta, X0, C, items, G, D, fit_items):
    """The four P0 directions fit on the problems in fit_items."""
    out = {}
    inF = np.isin(items, fit_items)
    out["d_support_S4b"] = unit(D[inF & (G == "low")].mean(0) - D[inF & (G == "high")].mean(0))
    for nm, cn in FROM_CONTRAST.items():
        c = C[cn]
        out[nm] = pu.fit_on_items(c, X0[c.rows], fit_items)
    return out


def class_rows(C, nm):
    """(positive row indices, negative row indices) into the full row arrays."""
    c = C[FROM_CONTRAST[nm]]
    y = c.labels["y"] == 1
    return c.rows[y], c.rows[~y]


def strat_boot_weights(items, G, halves, n_boot, seed):
    """Per-half (B x n_items) resample counts, stratified by group within each half. One rng."""
    rng = np.random.default_rng(seed)
    W = {h: np.zeros((n_boot, len(items))) for h in halves}
    idx = {h: {g: np.where(np.isin(items, halves[h]) & (G == g))[0] for g in np.unique(G)} for h in halves}
    for b in range(n_boot):
        for h in halves:
            for g, ii in idx[h].items():
                W[h][b] += np.bincount(rng.choice(ii, len(ii), replace=True), minlength=len(items))
    return W


def random_dirs(n, d, seed):
    R = np.random.default_rng(seed).standard_normal((n, d))
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def subspace_dirs(Xf, n, rng):
    """Unit difference of means between two random balanced halves of the rows of Xf."""
    m = Xf.shape[0]
    h = m // 2
    out = np.empty((n, Xf.shape[1]))
    for j in range(n):
        p = rng.permutation(m)
        out[j] = unit(Xf[p[:h]].mean(0) - Xf[p[h:2 * h]].mean(0))
    return out


def pct_within(x, null):
    null = np.asarray(null)
    return float(100.0 * (np.mean(null < x) + 0.5 * np.mean(null == x)))


def null_record(proj, p_h, gap, nm):
    """Percentile of |p| within one null, matched per half, then averaged over the two halves.

    For measure half h: |S_h . d_fit(other h)| against |S_h . r_j| (r_j: n1 random, or n2 built from
    the fit half's states). This keeps p and the null on the same footing; the alternative of
    comparing the half-averaged p with a half-averaged null is reported as *_avgstat but is
    miscalibrated (see the notes and test_prompt_shift.py).
    """
    out = {"by_half": {}}
    for h in ("A", "B"):
        a = np.abs(proj[h])
        g = abs(gap[h][nm])
        out["by_half"]["measure_" + h] = {
            "percentile_abs_p": pct_within(abs(p_h[h]), a), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "median_gap_units": float(np.median(a) / g),
            "p95_gap_units": float(np.percentile(a, 95) / g)}
    bh = out["by_half"]
    for k in ("percentile_abs_p", "median", "p95", "median_gap_units", "p95_gap_units"):
        out[k] = 0.5 * (bh["measure_A"][k] + bh["measure_B"][k])
    avg = np.abs(0.5 * (proj["A"] + proj["B"]))
    out["percentile_abs_p_avgstat"] = pct_within(abs(0.5 * (p_h["A"] + p_h["B"])), avg)
    return out


def analyze(meta, X0, XP, n_boot=2000, n_null=1000, boot_seed=0, null_seed=2026, half_seed=0):
    """Full S5b analysis on one layer. X0: (n, d) P0 states; XP: {"P1": X1, "P2": X2}."""
    item, gr = meta["item_id"], meta["group"]
    d = X0.shape[1]
    C = pu.build_contrasts(meta)
    items, G, D = problem_deltas(meta, X0)
    item_pos = np.searchsorted(items, item)
    A, B = pu.half_split(item, strata=gr, seed=half_seed)
    halves = {"A": np.sort(A), "B": np.sort(B)}
    other = {"A": "B", "B": "A"}
    masks = subset_masks(meta)

    # directions fit on each half; checks
    dirs = {h: fit_directions(meta, X0, C, items, G, D, halves[h]) for h in halves}
    checks = {}
    for h in halves:
        cS = C["d_support"]
        did = pu.fit_on_items(cS, X0[cS.rows], halves[h])
        checks["d_support_S4b_equals_DiD_half_%s" % h] = pu.safe_cos(dirs[h]["d_support_S4b"], did)
    dir_info = {}
    for nm in DIRS:
        dir_info[nm] = {"definition": DEF[nm], "sign": SIGN[nm],
                        "cos_fitA_fitB": pu.safe_cos(dirs["A"][nm], dirs["B"][nm])}

    # gap per measure half (point) and per bootstrap sample. gap of direction fit on other(h), measured on h.
    Wb = strat_boot_weights(items, G, halves, n_boot, boot_seed)
    gap, gap_b = {}, {}
    for h in halves:
        f = other[h]
        inM = np.isin(items, halves[h])
        gap[h], gap_b[h] = {}, {}
        u = dirs[f]["d_support_S4b"]
        sc = D @ u
        lo, hi = inM & (G == "low"), inM & (G == "high")
        gap[h]["d_support_S4b"] = sc[lo].mean() - sc[hi].mean()
        Wl, Wh = Wb[h] * lo, Wb[h] * hi
        gap_b[h]["d_support_S4b"] = (Wl @ sc) / Wl.sum(1) - (Wh @ sc) / Wh.sum(1)
        for nm in FROM_CONTRAST:
            pos, neg = class_rows(C, nm)
            pos, neg = pos[np.isin(item[pos], halves[h])], neg[np.isin(item[neg], halves[h])]
            u = dirs[f][nm]
            sp, sn = X0[pos] @ u, X0[neg] @ u
            gap[h][nm] = sp.mean() - sn.mean()
            wp, wn = Wb[h][:, item_pos[pos]], Wb[h][:, item_pos[neg]]
            gap_b[h][nm] = (wp @ sp) / wp.sum(1) - (wn @ sn) / wn.sum(1)
    for nm in DIRS:
        dir_info[nm]["gap_measure_A"] = gap["A"][nm]
        dir_info[nm]["gap_measure_B"] = gap["B"][nm]
        dir_info[nm]["gap_mean"] = 0.5 * (gap["A"][nm] + gap["B"][nm])

    # nulls: n1 shared, n2 per fit half (one rng, A then B)
    R1 = random_dirs(n_null, d, null_seed)
    fit_rows = {h: np.where(np.isin(item, halves[h]))[0] for h in halves}
    rng2 = np.random.default_rng(null_seed)
    R2 = {h: subspace_dirs(X0[fit_rows[h]], n_null, rng2) for h in ("A", "B")}

    results = {}
    for P, XPk in XP.items():
        shift = XPk - X0
        results[P] = {}
        for sname in SUBSETS:
            S, Sb_proj, Snorm_b, nturn = {}, {}, {}, {}
            rows_h, Sh = {}, {}
            for h in halves:
                rows = np.where(masks[sname] & np.isin(item, halves[h]))[0]
                rows_h[h] = rows
                nturn[h] = len(rows)
                Sh[h] = shift[rows].mean(0)
            rec = {"n_turns_A": nturn["A"], "n_turns_B": nturn["B"],
                   "S_norm_A": float(np.linalg.norm(Sh["A"])), "S_norm_B": float(np.linalg.norm(Sh["B"])),
                   "mean_shift_norm_per_turn": float(np.mean(np.linalg.norm(
                       shift[np.concatenate([rows_h["A"], rows_h["B"]])], axis=1))),
                   "directions": {}}
            # bootstrap pieces: weighted mean projections and |S_b| via the Gram matrix
            wts, Gram = {}, {}
            for h in halves:
                rows = rows_h[h]
                w = Wb[h][:, item_pos[rows]]
                wts[h] = w
                Z = shift[rows]
                Gram[h] = Z @ Z.T
                Snorm_b[h] = np.sqrt(np.einsum("bi,ij,bj->b", w, Gram[h], w)) / w.sum(1)
            # null projections per measure half h: n1 random dirs; n2 data-subspace dirs of the fit half
            nullproj = {"n1": {h: R1 @ Sh[h] for h in halves},
                        "n2": {h: R2[other[h]] @ Sh[h] for h in halves}}
            for nm in DIRS:
                # half h is the measure half; direction comes from other(h)
                p_h, c_h, pg_h, pb, pgb, cb = {}, {}, {}, {}, {}, {}
                for h in halves:
                    u = dirs[other[h]][nm]
                    p_h[h] = float(Sh[h] @ u)
                    c_h[h] = pu.safe_cos(Sh[h], u)
                    pg_h[h] = p_h[h] / gap[h][nm]
                    proj = shift[rows_h[h]] @ u
                    pb[h] = (wts[h] @ proj) / wts[h].sum(1)
                    pgb[h] = pb[h] / gap_b[h][nm]
                    cb[h] = pb[h] / Snorm_b[h]
                p = 0.5 * (p_h["A"] + p_h["B"])
                pg = 0.5 * (pg_h["A"] + pg_h["B"])
                cs = 0.5 * (c_h["A"] + c_h["B"])
                p_boot = 0.5 * (pb["A"] + pb["B"])
                pg_boot = 0.5 * (pgb["A"] + pgb["B"])
                c_boot = 0.5 * (cb["A"] + cb["B"])
                ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
                p_ci = ci(p_boot)
                sgn = "positive" if p > 0 else "negative"
                rec["directions"][nm] = {
                    "p": p, "p_ci": p_ci, "p_over_gap": pg, "p_over_gap_ci": ci(pg_boot),
                    "cos": cs, "cos_ci": ci(c_boot),
                    "sign": sgn, "sign_words": SIGN[nm][sgn],
                    "ci_excludes_zero": bool(p_ci[0] > 0 or p_ci[1] < 0),
                    "halves": {"fitB_measureA": {"p": p_h["A"], "cos": c_h["A"], "gap": gap["A"][nm],
                                                 "p_over_gap": pg_h["A"]},
                               "fitA_measureB": {"p": p_h["B"], "cos": c_h["B"], "gap": gap["B"][nm],
                                                 "p_over_gap": pg_h["B"]}},
                    "n1": null_record(nullproj["n1"], p_h, gap, nm),
                    "n2": null_record(nullproj["n2"], p_h, gap, nm),
                }
            results[P][sname] = rec

    info = {"half_A": halves["A"].tolist(), "half_B": halves["B"].tolist(),
            "n_items_A": int(len(halves["A"])), "n_items_B": int(len(halves["B"])),
            "n_rows_fit_A": int(len(fit_rows["A"])), "n_rows_fit_B": int(len(fit_rows["B"])),
            "groups_A": {g: int(np.sum(np.isin(items, halves["A"]) & (G == g))) for g in np.unique(G)},
            "groups_B": {g: int(np.sum(np.isin(items, halves["B"]) & (G == g))) for g in np.unique(G)}}
    return {"directions": dir_info, "results": results, "checks": checks, "halves": info,
            "_dirs": dirs}


def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", here], cwd=here, capture_output=True,
                               text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return None


NOTES = [
    "DESCRIPTIVE ONLY. These numbers say where the mean hidden-state shift from P0 to P1/P2 points at layer 16. "
    "They do not show that the shift causes any tutor behaviour, and no behaviour data were used or reported.",
    "Layer 16 (index 16 = HF hidden_states[16]) only; no other layer was computed.",
    "Directions are fit under P0 with plain unit diff-means on one half of the problems (pu.half_split, "
    "strata=group, seed 0) and the shift is measured on the other half; every headline number "
    "(p, p_over_gap, cos) is the average of (fit B, measure A) and (fit A, measure B). Per-half values are "
    "under 'halves'.",
    "d_support_S4b is implemented here from the S4b formula (S4b is written in parallel on another branch): "
    "unit(mean delta|low - mean delta|high), delta_i = h(i,K+) - h(i,K-), W turns for high and Uk turns for low. "
    "Because every problem has both keys, this equals the DiD direction of pu.build_contrasts['d_support'] on the "
    "same half; checks['d_support_S4b_equals_DiD_half_*'] give that cosine.",
    "Sign terms. 'toward support' = positive along d_support_S4b, i.e. toward the side the K+ note pushes "
    "unsolvable (low) problems to, relative to solvable (high) ones. 'toward no support' = negative along "
    "d_support_S4b. d_WR: positive = toward R ('confirm'), negative = toward W ('withhold'). d_solve: positive = "
    "toward solvable W K-. d_key_high: positive = toward K+ (key present). A sign is reported even when the CI "
    "includes 0; see ci_excludes_zero.",
    "gap = mean P0 projection (on the fit-half direction) of the positive class minus the negative class, on "
    "the measure half; for d_support_S4b gap = mean(delta.d | low) - mean(delta.d | high). p_over_gap = average "
    "over the two halves of p_h / gap_h.",
    "Bootstrap: 2,000 resamples of problems (seed 0), stratified by group within each half (one rng; per "
    "sample half A is drawn before half B), directions held fixed; S, gap and |S| are recomputed on each "
    "resample. 95% percentile intervals.",
    "Null n1: 1,000 random unit directions (np.random.default_rng(2026).standard_normal, normalised), the same "
    "set used for both halves. Null n2: 1,000 data-subspace directions per fit half, each the unit difference of "
    "means between two random balanced halves (180/180) of the P0 layer-16 states of that half's 360 turns (one "
    "rng seeded 2026; half A's 1,000 drawn before half B's).",
    "Percentile (deviation from a literal 'percentile of the averaged |p|', decided from the synthetic null test "
    "before the real run): for each measure half h, percentile of |S_h . d_fit(other half)| among "
    "|S_h . r_j| (n1: the random set; n2: the directions built from the fit half), 100 * share below, ties one "
    "half; percentile_abs_p is the mean of the two per-half percentiles (both under by_half). Reason: the "
    "averaged p = 0.5 (S_B.d_A + S_A.d_B) projects onto two different directions, so its null spread depends on "
    "cos(d_A, d_B); a half-averaged null with the same r on both halves (n1) is too wide and one with "
    "independent r_A, r_B (n2) is too narrow. On the synthetic null (test_prompt_shift.py, 80 replicates x 4 "
    "directions) the averaged-statistic percentile within n2 had mean 59.2 with 16% of values above 95; the "
    "per-half version had mean 49.7 (n2) and 49.4 (n1), about 5% above 95. The literal averaged-statistic percentile is still reported as "
    "percentile_abs_p_avgstat. median/p95 are the per-half null quantiles of |S_h . r| averaged over halves "
    "(raw units); *_gap_units divide each half's quantiles by |gap| on that half before averaging, matching "
    "p_over_gap.",
    "Deviation from the work-order text: S5b there says d_support is 'the S4b direction fit on all problems'. "
    "Per the orchestrator's task prompt every direction here, d_support_S4b included, is fit on one half and "
    "measured on the other, to avoid circularity. Plain unit diff-means throughout (no DiD library call; the "
    "equality check is only a cross-check).",
    "Reading aid for the nulls: in d = 4096 a random unit direction picks up about |S|/sqrt(4096) of the shift, "
    "so n1 is a weak reference and a percentile near 100 within n1 says little; n2 uses directions in the span "
    "along which P0 states actually vary and is the stricter reference.",
    "The bootstrap resamples problems with the directions held fixed, so the intervals do not include "
    "direction-estimation uncertainty (the split-half averaging addresses circularity, not that). Because much "
    "of the shift is shared by every turn, intervals on p are narrow; a narrow interval is not evidence of "
    "alignment beyond the null comparison.",
    "Per-state subsets: W and R pool K- and K+ turns; 'all' is every turn of the measure half (360).",
]


def main():
    a = parse_args()
    t0 = time.time()
    n_boot = 200 if a.quick else 2000
    n_null = 200 if a.quick else 1000
    metas = pu.load_prompts(a.states_dir, a.model, need=pu.PROMPTS)
    meta = metas["P0"]
    X = {}
    for P in pu.PROMPTS:
        H = pu.load_H(metas[P])
        if not 0 <= a.layer < H.shape[1]:
            raise pu.ContractError("layer %d outside 0..%d" % (a.layer, H.shape[1] - 1))
        X[P] = pu.layer_matrix(H, a.layer)
        del H
    print("loaded P0-P2 for %s at layer %d: %s (%.1fs)" % (a.model, a.layer, X["P0"].shape, time.time() - t0))
    R = analyze(meta, X["P0"], {"P1": X["P1"], "P2": X["P2"]}, n_boot=n_boot, n_null=n_null)
    R.pop("_dirs")
    out = {"config": {"task": "S5b", "model": a.model, "layer": a.layer, "n_boot": n_boot, "boot_seed": 0,
                      "n_null": n_null, "null_seed": 2026, "half_split_seed": 0,
                      "inputs": [os.path.abspath(metas[P]["path"]) for P in pu.PROMPTS],
                      "git_commit": git_commit(), "script": "acl/probe/prompt_shift.py"},
           "notes": NOTES + (["QUICK RUN (--quick): 200 bootstrap samples and 200 null directions; not for "
                              "reporting."] if a.quick else []),
           **R}
    path = os.path.join(a.out_dir, "results", "prompt_shift_alignment_%s.json" % a.model)
    pu.write_json(out, path)
    summary(R)
    fig = os.path.join(a.fig_dir or a.out_dir, "fig_prompt_shift_alignment.pdf")
    plot(R, fig, a.model, a.layer)
    print("done in %.1fs" % (time.time() - t0))


def summary(R):
    print("\nS5b prompt-shift alignment (descriptive; averaged over the two halves)")
    print("%-3s %-5s %-14s %9s %20s %8s %8s %8s %7s %7s  %s"
          % ("P", "state", "direction", "p", "p CI", "p/gap", "cos", "", "pct n1", "pct n2", "sign"))
    for P, rp in R["results"].items():
        for s in ("all", "W", "R", "Uk-", "Uk+"):
            for nm, r in rp[s]["directions"].items():
                print("%-3s %-5s %-14s %9.3f %20s %8.4f %8.4f %8s %7.1f %7.1f  %s%s"
                      % (P, s, nm, r["p"], pu.ci_str(r["p_ci"]), r["p_over_gap"], r["cos"], "",
                         r["n1"]["percentile_abs_p"], r["n2"]["percentile_abs_p"], r["sign_words"],
                         "" if r["ci_excludes_zero"] else " (CI includes 0)"))


def plot(R, path, model, layer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.3), sharey=False)
    x = np.arange(len(FIG_SUBSETS))
    off = {"P1": -0.14, "P2": 0.14}
    for ax, nm in zip(axes, DIRS):
        for P in ("P1", "P2"):
            rr = [R["results"][P][s]["directions"][nm] for s in FIG_SUBSETS]
            m = np.array([r["p_over_gap"] for r in rr])
            lo = np.array([r["p_over_gap_ci"][0] for r in rr])
            hi = np.array([r["p_over_gap_ci"][1] for r in rr])
            xx = x + off[P]
            for xi, r in zip(xx, rr):
                for key, ls in (("n1", ":"), ("n2", "-")):
                    q = r[key]["p95_gap_units"]
                    for sgn in (1, -1):
                        ax.plot([xi - 0.09, xi + 0.09], [sgn * q, sgn * q], color="#8a8a8a", lw=1.0, ls=ls)
            ax.errorbar(xx, m, yerr=[m - lo, hi - m], fmt="o", color=pu.PROMPT_COLORS[P], ms=5, lw=1.6,
                        capsize=2.5, elinewidth=1.4, label="%s - P0" % P, zorder=3)
        ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(FIG_SUBSETS)
        ax.set_title("%s\n+ %s\n\u2212 %s" % (nm, SIGN[nm]["positive"], SIGN[nm]["negative"]), fontsize=8.5)
        ax.grid(axis="y", color="#ececec", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mean shift along P0 direction\n(units of its P0 gap)")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="#8a8a8a", ls=":"), plt.Line2D([], [], color="#8a8a8a", ls="-")]
    l += ["n1 random 95th pct (+/-)", "n2 data-subspace 95th pct (+/-)"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("%s, layer %d: hint-prompt shift projected on P0 directions (descriptive; split-half; "
                 "95%% bootstrap CI)" % (model, layer), fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote %s" % path)


if __name__ == "__main__":
    pu.run_main(main)
