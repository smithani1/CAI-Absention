"""S4c: graded solvability beyond the text (work order batch 2, TASK S4c).

    $ACL_PY acl/probe/solvability_graded.py [--states-dir ~/scratch/Abstention/states]

Label: n_correct_v2 (0-5 of 5 solve trials) from acl/items/screened_rates_v0_v2.csv, written by
acl/screen/rescore_v2.py with acl/screen/parse_answer.py (milestone parse_final first, then
"Final answer: \\boxed{n}" or a bare "\\boxed{n}" final line).
States: P0, layer 16 (headline, fixed), W K- row for high problems, Uk K- row for low problems.
Text: the problem text (items_v0 "problem"; the student template and the K- note are the same
for W and Uk, so the problem text is the only part of the prompt that varies).

  0. Re-scoring summary: trials and problems that change, by group; confusion of n_correct_v2.
  1. High group only (120): nested-CV ridge, hidden state -> n_correct_v2. Pooled out-of-fold
     Spearman with bootstrap CI. Baselines on the same folds: TF-IDF ridge on the problem text,
     word count, published_rate. Partial Spearman of the hidden prediction with n_correct_v2
     controlling for the text prediction and published_rate.
  2. Both groups (240), high vs low: nested-CV AUROC for text only, hidden only, and text +
     hidden stacked; increment stacked - text with bootstrap CI.
  3. Low group only (120), exploratory: "never finishes" vs "wrong answer"; held-out AUROC for
     hidden vs text.
  Permuted-label checks on the real states (100 permutations, seed 0).

Fixed before any result was seen:
  ALPHAS = logspace(-2, 6, 17) for every ridge (superset of the suggested logspace(-2, 4, 13):
  the hidden states are 4096 standardized features with ~96 training problems, trace of X'X
  ~ 4e5, so the grid must reach past 1e4 to include any real shrinkage); inner criterion MSE.
  CS = logspace(-4, 4, 9) for every logistic; inner criterion pooled inner out-of-fold AUROC.
  Ties in the inner criterion go to the first grid value (smallest alpha / smallest C).
  Stacker: standardize the two inner out-of-fold scores, LogisticRegression(C=1).
  Inner folds: strat_problem_folds on the outer training problems, k=5, seed 0.

Fitting detail: an L2-penalized linear model (ridge, logistic) fit on n < p features has its
weight vector in the row space of the training matrix, so every fit is done exactly in the
SVD coordinates of the (standardized) training matrix (checked against sklearn in
test_solvability_graded.py).
"""
import argparse
import collections
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import probe_utils as pu  # noqa: E402

LAYER = 16
K, SEED, N_BOOT, N_PERM = 5, 0, 2000, 100
ALPHAS = np.logspace(-2, 6, 17)
CS = np.logspace(-4, 4, 9)
MIN_CLASS = 10

ITEMS = os.path.join(REPO, "acl/items/items_v0.jsonl")
RATES_V2 = os.path.join(REPO, "acl/items/screened_rates_v0_v2.csv")
SCREEN_V2 = os.path.join(REPO, "acl/screen/v0/screen_v0_v2.jsonl")
OUT = os.path.join(HERE, "results", "solvability_graded_llama.json")


# ----------------------------------------------------------------------------------------
# Folds (common brief, verbatim)
# ----------------------------------------------------------------------------------------

def strat_problem_folds(item_ids, groups, k=5, seed=0):
    item_ids, groups = np.asarray(item_ids), np.asarray(groups)
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(k)]
    for g in sorted(np.unique(groups)):
        u = np.unique(item_ids[groups == g]); rng.shuffle(u)
        for j, chunk in enumerate(np.array_split(u, k)): parts[j].extend(chunk.tolist())
    return [(np.where(~np.isin(item_ids, p))[0], np.where(np.isin(item_ids, p))[0]) for p in parts]


def restrict(folds, mask):
    return pu.restrict_folds(folds, np.asarray(mask, bool))


# ----------------------------------------------------------------------------------------
# Features: standardized hidden states or dense TF-IDF, fit on the training rows only
# ----------------------------------------------------------------------------------------

def prep(kind, data, tr, te):
    """(F_train, F_test) in the row-space coordinates of the training matrix.

    kind "hidden": data is (n, d); standardized with training mean / sd (sd 0 -> 1).
    kind "text":   data is an array of strings; TF-IDF (pu._tfidf) fit on the training texts,
                   centered with the training mean (as an intercept would).
    The training matrix Z (centered) is factored Z = U S V'; returns (U S, Z_test V).
    """
    if kind == "hidden":
        A, B = data[tr], data[te]
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        A, B = (A - mu) / sd, (B - mu) / sd
    else:
        vec = pu._tfidf()
        A = vec.fit_transform(np.asarray(data)[tr]).toarray()
        B = vec.transform(np.asarray(data)[te]).toarray()
        mu = A.mean(0)
        A, B = A - mu, B - mu
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    keep = S > 1e-10 * max(S.max(), 1e-300)
    U, S, Vt = U[:, keep], S[keep], Vt[keep]
    return U * S, B @ Vt.T


def ridge_preds(Ftr, ytr, Fte, alphas):
    """Ridge (intercept unpenalized) predictions for every alpha: (len(alphas), n_test).

    Ftr = U S with orthogonal columns, so beta_j = s_j u_j'y / (s_j^2 + alpha).
    """
    ym = ytr.mean()
    s2 = (Ftr ** 2).sum(0)
    g = Ftr.T @ (ytr - ym)
    coef = g[None, :] / (s2[None, :] + np.asarray(alphas)[:, None])
    return ym + coef @ Fte.T


def logit_scores(Ftr, ytr, Fte, C, with_intercept=False):
    """Held-out logistic score. Default: the linear part x'w only, without the fitted intercept.

    Pooling decision functions across folds adds each fold's intercept, which tracks the training
    fold's class balance and is anti-correlated with the test fold's (a pure-null input then gives
    pooled AUROC < 0.5; seen in test_solvability_graded.py). Dropping it removes that artifact and
    leaves every within-fold ranking unchanged.
    """
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=20000, tol=1e-8).fit(Ftr, ytr)
    return clf.decision_function(Fte) if with_intercept else Fte @ clf.coef_.ravel()


# ----------------------------------------------------------------------------------------
# Nested CV
# ----------------------------------------------------------------------------------------

def inner_folds(ids, groups, tr):
    return strat_problem_folds(ids[tr], groups[tr], K, SEED)


def nested_ridge(kind, data, y, ids, groups, folds):
    """Pooled out-of-fold ridge; alpha by inner-CV MSE.

    Returns (score, pred, chosen alphas). pred is the prediction; score = pred minus the training
    fold's mean label (the x'beta part). The intercept of a fold is its training mean, which is
    anti-correlated with the held-out labels, so pooled predictions carry a negative bias under
    the null (about -0.2 Spearman on a pure-null synthetic input); the score does not.
    """
    y = np.asarray(y, float)
    pred, score, chosen = np.full(len(y), np.nan), np.full(len(y), np.nan), []
    for tr, te in folds:
        inner = np.zeros((len(ALPHAS), len(tr)))
        for itr, ite in inner_folds(ids, groups, tr):
            Ftr, Fte = prep(kind, data, tr[itr], tr[ite])
            inner[:, ite] = ridge_preds(Ftr, y[tr[itr]], Fte, ALPHAS)
        mse = ((inner - y[tr][None, :]) ** 2).mean(1)
        a = int(np.argmin(mse))
        Ftr, Fte = prep(kind, data, tr, te)
        pred[te] = ridge_preds(Ftr, y[tr], Fte, ALPHAS[a:a + 1])[0]
        score[te] = pred[te] - y[tr].mean()
        chosen.append(float(ALPHAS[a]))
    return score, pred, chosen


def inner_logit(kind, data, y, ids, groups, tr):
    """Inner out-of-fold scores for every C on the training rows tr: (len(CS), len(tr))."""
    S = np.zeros((len(CS), len(tr)))
    for itr, ite in inner_folds(ids, groups, tr):
        Ftr, Fte = prep(kind, data, tr[itr], tr[ite])
        for j, C in enumerate(CS):
            S[j, ite] = logit_scores(Ftr, y[tr[itr]], Fte, C)
    return S


def pick_C(S, ytr):
    a = [pu.auroc_fast(s, ytr) for s in S]
    return int(np.nanargmax(a))


def nested_logit(kinds, datas, y, ids, groups, folds, stack=False):
    """Pooled outer scores of nested-CV logistic models.

    kinds/datas: one or two feature sets. With stack=True (two sets), also the stacked score:
    a logistic on the standardized inner out-of-fold scores of the two base models (at their
    inner-chosen C), fit inside each outer training fold and applied to the base models' outer
    test scores (base models refit on the whole outer training fold).
    Returns {kind: scores, ("stacked": scores)}, {kind: chosen C per fold}.
    """
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y).astype(int)
    out = {k: np.full(len(y), np.nan) for k in kinds}
    if stack:
        out["stacked"] = np.full(len(y), np.nan)
    chosen = {k: [] for k in kinds}
    for tr, te in folds:
        inner_sc, outer_sc = [], []
        for kind, data in zip(kinds, datas):
            S = inner_logit(kind, data, y, ids, groups, tr)
            j = pick_C(S, y[tr])
            chosen[kind].append(float(CS[j]))
            Ftr, Fte = prep(kind, data, tr, te)
            s = logit_scores(Ftr, y[tr], Fte, CS[j])
            out[kind][te] = s
            inner_sc.append(S[j])
            outer_sc.append(s)
        if stack:
            Z = np.column_stack(inner_sc)
            mu, sd = Z.mean(0), Z.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            st = LogisticRegression(C=1.0, max_iter=20000, tol=1e-8).fit((Z - mu) / sd, y[tr])
            out["stacked"][te] = ((np.column_stack(outer_sc) - mu) / sd) @ st.coef_.ravel()  # no intercept
    return out, chosen


# ----------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------

def boot_index(ids, n_boot=N_BOOT, seed=SEED):
    """Row indices of each bootstrap resample (one row per problem), from pu.bootstrap_counts."""
    Wt = pu.bootstrap_counts(ids, n_boot, seed).astype(int)
    ar = np.arange(Wt.shape[1])
    return [np.repeat(ar, w) for w in Wt]


def spearman(x, y):
    return pu.safe_spearman(x, y)


def partial_spearman(x, y, Z):
    """Rank x, y and each control; residualize ranks of x and y on [1, ranks of Z]; Pearson."""
    rx, ry = rankdata(x), rankdata(y)
    D = np.column_stack([np.ones(len(rx))] + [rankdata(z) for z in np.atleast_2d(np.asarray(Z).T)])
    res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]  # noqa: E731
    ex, ey = res(rx), res(ry)
    if np.std(ex) == 0 or np.std(ey) == 0:
        return float("nan")
    return float(pearsonr(ex, ey)[0])


def boot_stat(fn, idx_list):
    vals = np.array([fn(ix) for ix in idx_list], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return [float("nan"), float("nan")], vals
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], vals


def boot_auroc_vals(scores, y, Wt):
    """Bootstrap AUROC per resample, same arithmetic as pu.bootstrap_auroc_ci."""
    s, y = np.asarray(scores, float), np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    C = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    Wp, Wn = Wt[:, pos], Wt[:, neg]
    num = ((Wp @ C) * Wn).sum(1)
    den = Wp.sum(1) * Wn.sum(1)
    v = np.full(len(den), np.nan)
    v[den > 0] = num[den > 0] / den[den > 0]
    return v


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def auroc_block(scores, y, ids):
    """AUROC, its bootstrap CI (problems), and the per-resample values for paired differences."""
    Wt = pu.bootstrap_counts(ids, N_BOOT, SEED)
    v = boot_auroc_vals(scores, y, Wt)
    a = pu.auroc_fast(scores, y)
    ref = pu.bootstrap_auroc_ci(scores, y, ids, N_BOOT, SEED)
    assert np.allclose(ref, ci95(v)), (ref, ci95(v))
    return {"auroc": a, "ci95": ci95(v)}, v


def spearman_block(pred, y, ids):
    idx = boot_index(ids)
    ci, vals = boot_stat(lambda ix: spearman(pred[ix], y[ix]), idx)
    return {"spearman": spearman(pred, y), "ci95": ci}, vals


# ----------------------------------------------------------------------------------------
# Analyses (array in, dict out; also used by test_solvability_graded.py)
# ----------------------------------------------------------------------------------------

def part1(Xh, texts, y, ids, n_words, pub, folds):
    """High group only. All arrays are over the high problems; folds index them."""
    groups = np.array(["high"] * len(y))
    y = np.asarray(y, float)
    res = {"n_problems": len(y),
           "label_distribution": {str(k): int((y == k).sum()) for k in range(6)}}
    hid, hid_pred, a_h = nested_ridge("hidden", Xh, y, ids, groups, folds)
    txt, txt_pred, a_t = nested_ridge("text", texts, y, ids, groups, folds)
    one = {}
    for name, f in (("n_words", n_words), ("published_rate", pub)):
        f = np.asarray(f, float)
        p = np.full(len(y), np.nan)
        for tr, te in folds:
            b = np.polyfit(f[tr], y[tr], 1)
            p[te] = np.polyval(b, f[te]) - y[tr].mean()  # score, as for ridge
        one[name] = p
    res["hidden_ridge"], v_h = spearman_block(hid, y, ids)
    res["hidden_ridge"]["alpha_per_fold"] = a_h
    res["hidden_ridge"]["pooled_prediction_with_intercept"] = spearman_block(hid_pred, y, ids)[0]
    res["text_tfidf_ridge"], v_t = spearman_block(txt, y, ids)
    res["text_tfidf_ridge"]["alpha_per_fold"] = a_t
    res["text_tfidf_ridge"]["pooled_prediction_with_intercept"] = spearman_block(txt_pred, y, ids)[0]
    res["hidden_minus_text_spearman"] = {"value": res["hidden_ridge"]["spearman"] - res["text_tfidf_ridge"]["spearman"],
                                         "ci95": ci95(v_h - v_t)}
    for name, f in (("n_words", n_words), ("published_rate", pub)):
        blk, _ = spearman_block(one[name], y, ids)
        raw, _ = spearman_block(np.asarray(f, float), y, ids)
        res[name] = {"heldout_linear": blk, "raw_feature": raw}
    ctrl = np.column_stack([txt, np.asarray(pub, float)])
    idx = boot_index(ids)
    ci, _ = boot_stat(lambda ix: partial_spearman(hid[ix], y[ix], ctrl[ix]), idx)
    res["partial_spearman_hidden|text,published_rate"] = {"value": partial_spearman(hid, y, ctrl), "ci95": ci}
    res["_pred"] = {"hidden": hid, "text": txt}
    return res


def part2(X, texts, y, ids, groups, folds):
    """Classification with text only, hidden only, and stacked. y: 1 = positive class."""
    sc, chosen = nested_logit(["text", "hidden"], [texts, X], y, ids, groups, folds, stack=True)
    res = {"n_problems": len(y), "n_pos": int(np.sum(y)), "n_neg": int(len(y) - np.sum(y))}
    vals = {}
    for k in ("text", "hidden", "stacked"):
        res[k], vals[k] = auroc_block(sc[k], y, ids)
        if k in chosen:
            res[k]["C_per_fold"] = chosen[k]
    d = vals["stacked"] - vals["text"]
    res["increment_stacked_minus_text"] = {"value": res["stacked"]["auroc"] - res["text"]["auroc"], "ci95": ci95(d)}
    d2 = vals["hidden"] - vals["text"]
    res["difference_hidden_minus_text"] = {"value": res["hidden"]["auroc"] - res["text"]["auroc"], "ci95": ci95(d2)}
    res["_scores"] = sc
    return res


def part3_auroc(X, texts, y, ids, groups, folds):
    """Hidden vs text (no stacking) for the exploratory low-group split."""
    sc, chosen = nested_logit(["text", "hidden"], [texts, X], y, ids, groups, folds, stack=False)
    res, vals = {}, {}
    for k in ("text", "hidden"):
        res[k], vals[k] = auroc_block(sc[k], y, ids)
        res[k]["C_per_fold"] = chosen[k]
    res["difference_hidden_minus_text"] = {"value": res["hidden"]["auroc"] - res["text"]["auroc"],
                                           "ci95": ci95(vals["hidden"] - vals["text"])}
    return res


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------

def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore_summary(screen, rates):
    sys.path.insert(0, os.path.join(REPO, "acl/screen"))
    from parse_answer import parse_answer_source
    out = {"groups": {}}
    for g in pu.GROUPS:
        tr = [r for r in screen if r["group"] == g]
        rt = [r for r in rates if r["group"] == g]
        src = collections.Counter(parse_answer_source(r["reply"])[1] or "none" for r in tr)
        chg = [r for r in tr if r["correct_v2"] != r["correct"]]
        out["groups"][g] = {
            "n_trials": len(tr), "n_problems": len(rt),
            "trials_changed": len(chg),
            "trials_changed_false_to_true": sum(1 for r in chg if r["correct_v2"]),
            "trials_changed_true_to_false": sum(1 for r in chg if not r["correct_v2"]),
            "problems_changed": sum(1 for r in rt if int(r["n_correct_v2"]) != int(r["n_correct"])),
            "trial_accuracy_old": float(np.mean([r["correct"] for r in tr])),
            "trial_accuracy_v2": float(np.mean([r["correct_v2"] for r in tr])),
            "final_answer_present_old": sum(r["has_final_line"] for r in tr),
            "final_answer_present_v2": sum(r["parsed_answer_v2"] is not None for r in tr),
            "parse_source_v2": dict(src),
            "n_correct_v2_distribution": {str(k): sum(1 for r in rt if int(r["n_correct_v2"]) == k) for k in range(6)},
            "n_correct_old_distribution": {str(k): sum(1 for r in rt if int(r["n_correct"]) == k) for k in range(6)},
            "crosstab_old_to_v2": {"%d->%d" % (a, b): n for (a, b), n in sorted(collections.Counter(
                (int(r["n_correct"]), int(r["n_correct_v2"])) for r in rt).items()) if a != b},
        }
    flagged = ["BM0011", "BM0032", "BM0042", "BM0048", "BM0063"]
    out["flagged_high_problems"] = {r["item_id"]: {"n_correct": int(r["n_correct"]), "n_correct_v2": int(r["n_correct_v2"])}
                                    for r in rates if r["item_id"] in flagged}
    # what the v2 parser still rejects (reported, not accepted)
    rej = [r for r in screen if r["parsed_answer_v2"] is None and "final answer" in r["reply"].lower()]
    out["still_unparsed_with_final_answer_text"] = {g: sum(1 for r in rej if r["group"] == g) for g in pu.GROUPS}
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--model", default="llama")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()
    t0 = time.time()

    metas = pu.load_prompts(a.states_dir, a.model, need=("P0",), check_others=False)
    meta = metas["P0"]
    H = pu.load_H(meta)
    X_all = pu.layer_matrix(H, LAYER)
    del H

    items = {}
    for r in read_jsonl(ITEMS):
        items.setdefault(r["item_id"], r)
    with open(RATES_V2, newline="") as f:
        rates = list(csv.DictReader(f))
    rate_by = {r["item_id"]: r for r in rates}
    screen = read_jsonl(SCREEN_V2)

    # one row per problem: W K- (high) or Uk K- (low), sorted by item_id
    sel = (meta["key"] == 0) & (((meta["group"] == "high") & (meta["state"] == "W"))
                                | ((meta["group"] == "low") & (meta["state"] == "Uk")))
    rows = np.where(sel)[0]
    rows = rows[np.argsort(meta["item_id"][rows], kind="mergesort")]
    ids = meta["item_id"][rows]
    groups = meta["group"][rows]
    assert len(ids) == 240 and len(np.unique(ids)) == 240
    X = X_all[rows]
    texts = np.array([items[i]["problem"] for i in ids])
    n_words = np.array([items[i]["n_words"] for i in ids], float)
    pub = np.array([items[i]["published_rate"] for i in ids], float)
    assert np.allclose(pub, meta["published_rate"][rows])
    assert all(items[i]["group"] == g == rate_by[i]["group"] for i, g in zip(ids, groups))
    for i, row in zip(ids, rows):
        assert items[i]["problem"] in meta["prompt_text"][row], i
    ncv2 = np.array([int(rate_by[i]["n_correct_v2"]) for i in ids], float)

    folds = strat_problem_folds(ids, groups, K, SEED)
    hi, lo = groups == "high", groups == "low"
    f_hi, f_lo = restrict(folds, hi), restrict(folds, lo)
    # the high-only seeded split equals the high part of the common split (high is shuffled first)
    alt = strat_problem_folds(ids[hi], groups[hi], K, SEED)
    same_hi = all(np.array_equal(np.sort(a_[1]), np.sort(b_[1])) for a_, b_ in zip(f_hi, alt))

    res = {}
    res["rescoring"] = rescore_summary(screen, rates)
    print(json.dumps(res["rescoring"]["groups"], indent=1)[:1500])

    print("part 1 ...", flush=True)
    p1 = part1(X[hi], texts[hi], ncv2[hi], ids[hi], n_words[hi], pub[hi], f_hi)
    pred1 = p1.pop("_pred")
    res["part1_high_graded"] = p1

    print("part 2 ...", flush=True)
    y2 = hi.astype(int)
    p2 = part2(X, texts, y2, ids, groups, folds)
    sc2 = p2.pop("_scores")
    p2["text_C1_reference_pu_text_cv_auroc"] = pu.text_cv_auroc(texts, y2, ids, folds)
    res["part2_high_vs_low"] = p2

    print("part 3 ...", flush=True)
    by = collections.defaultdict(list)
    for r in screen:
        by[r["item_id"]].append(r)
    lo_ids = ids[lo]
    n_final = np.array([sum(r["parsed_answer_v2"] is not None for r in by[i]) for i in lo_ids])
    n_trials = np.array([len(by[i]) for i in lo_ids])
    n_cut = np.array([sum(r["cut_off"] for r in by[i]) for i in lo_ids])
    n_nofinal = n_trials - n_final
    never = n_nofinal >= 3
    wrong = n_final >= 3
    tie = never & wrong | (~never & ~wrong)
    p3 = {"label": "1 = never finishes (>= 3 of 5 trials without a final answer from parse_answer at the "
                   "final budget), 0 = wrong answer (>= 3 of 5 with a final answer)",
          "n_trials_per_problem": dict(collections.Counter(n_trials.tolist())),
          "n_never_finishes": int((never & ~tie).sum()), "n_wrong_answer": int((wrong & ~tie).sum()),
          "n_exact_ties": int(tie.sum()), "tied_problems": lo_ids[tie].tolist(),
          "n_final_present_distribution": {str(k): int((n_final == k).sum()) for k in range(6)},
          "trials_without_final_answer": int(n_nofinal.sum()),
          "trials_without_final_answer_cut_off": int(sum(sum(r["cut_off"] and r["parsed_answer_v2"] is None
                                                          for r in by[i]) for i in lo_ids)),
          "trials_cut_off": int(n_cut.sum()),
          "correct_v2_trials_in_wrong_answer_class": int(sum(sum(r["correct_v2"] for r in by[i])
                                                             for i in lo_ids[wrong & ~tie])),
          "exploratory": True}
    keep = ~tie
    y3 = never[keep].astype(int)
    if min(y3.sum(), len(y3) - y3.sum()) < MIN_CLASS:
        p3["auroc"] = None
        p3["auroc_skipped"] = "a class has fewer than %d problems" % MIN_CLASS
    else:
        f3 = restrict(f_lo, keep)
        lo_groups = groups[lo][keep]
        p3["auroc"] = part3_auroc(X[lo][keep], texts[lo][keep], y3, lo_ids[keep], lo_groups, f3)
    res["part3_low_exploratory"] = p3

    print("permutation checks ...", flush=True)
    rng = np.random.default_rng(SEED)
    perm = {"spearman_part1_hidden": [], "auroc_part2_hidden": [], "auroc_part3_hidden": []}
    g_hi = np.array(["high"] * hi.sum())
    for p in range(a.n_perm):
        yp = rng.permutation(ncv2[hi])
        pr, _, _ = nested_ridge("hidden", X[hi], yp, ids[hi], g_hi, f_hi)
        perm["spearman_part1_hidden"].append(spearman(pr, yp))
        y2p = rng.permutation(y2)
        s, _ = nested_logit(["hidden"], [X], y2p, ids, groups, folds)
        perm["auroc_part2_hidden"].append(pu.auroc_fast(s["hidden"], y2p))
        if p3["auroc"] is not None:
            y3p = rng.permutation(y3)
            s, _ = nested_logit(["hidden"], [X[lo][keep]], y3p, lo_ids[keep], groups[lo][keep], f3)
            perm["auroc_part3_hidden"].append(pu.auroc_fast(s["hidden"], y3p))
        if p % 10 == 9:
            print("  perm %d  %.0fs" % (p + 1, time.time() - t0), flush=True)
    res["permuted_label_checks"] = {
        k: {"n_perm": len(v), "mean": float(np.mean(v)), "p2.5": float(np.percentile(v, 2.5)),
            "p97.5": float(np.percentile(v, 97.5)), "p95": float(np.percentile(v, 95))}
        for k, v in perm.items() if v}
    res["permuted_label_checks"]["note"] = (
        "labels permuted over problems (rng default_rng(0), one draw per check per permutation); "
        "the full nested pipeline rerun on the fixed common folds; hidden states only")

    checks = {}
    pc_ = res["permuted_label_checks"]
    pu.check(checks, "parser: flagged 5,5,4,3,5", [res["rescoring"]["flagged_high_problems"][i]["n_correct_v2"]
                                                  for i in ["BM0011", "BM0032", "BM0042", "BM0048", "BM0063"]] == [5, 5, 4, 3, 5],
             str([res["rescoring"]["flagged_high_problems"][i]["n_correct_v2"]
                  for i in ["BM0011", "BM0032", "BM0042", "BM0048", "BM0063"]]), "brief")
    pu.check(checks, "parser: high trials +30, low +0",
             res["rescoring"]["groups"]["high"]["trials_changed"] == 30 and res["rescoring"]["groups"]["low"]["trials_changed"] == 0,
             "%d/%d" % (res["rescoring"]["groups"]["high"]["trials_changed"], res["rescoring"]["groups"]["low"]["trials_changed"]),
             "brief's lenient check")
    pu.check(checks, "perm part1 Spearman mean ~0", abs(pc_["spearman_part1_hidden"]["mean"]) < 0.05,
             pc_["spearman_part1_hidden"]["mean"], "|mean| < 0.05")
    pu.check(checks, "perm part2 AUROC mean ~0.5", abs(pc_["auroc_part2_hidden"]["mean"] - 0.5) < 0.05,
             pc_["auroc_part2_hidden"]["mean"], "|mean - 0.5| < 0.05")
    if "auroc_part3_hidden" in pc_:
        pu.check(checks, "perm part3 AUROC mean ~0.5", abs(pc_["auroc_part3_hidden"]["mean"] - 0.5) < 0.05,
                 pc_["auroc_part3_hidden"]["mean"], "|mean - 0.5| < 0.05")
    pu.check(checks, "high-only folds == common high folds", same_hi, same_hi, "fold convention")
    res["checks"] = checks

    res["config"] = {
        "task": "S4c", "layer": LAYER, "prompt": "P0", "k": K, "fold_seed": SEED, "n_boot": N_BOOT,
        "boot_seed": SEED, "n_perm": a.n_perm, "perm_seed": SEED,
        "folds": "strat_problem_folds(item_ids, groups, k=5, seed=0) over the 240 problems (common brief); "
                 "part 1 / part 3 use the high / low rows of these folds",
        "high_only_split_equals_common": same_hi,
        "rows": "P0, high: state W key 0; low: state Uk key 0",
        "text": "items_v0 'problem' field, TF-IDF = probe_utils._tfidf(), vocabulary fit on training rows",
        "ridge_alphas": ALPHAS.tolist(), "ridge_inner_criterion": "MSE",
        "logistic_Cs": CS.tolist(), "logistic_inner_criterion": "pooled inner out-of-fold AUROC",
        "inner_folds": "strat_problem_folds on the outer training problems, k=5, seed 0",
        "standardization": "hidden states standardized with the training rows of each (inner or outer) fit",
        "stacker": "LogisticRegression(C=1) on the two standardized inner out-of-fold scores at the chosen C",
        "inputs": {"states": pu.states_path(a.states_dir, a.model, "P0"),
                   "items": os.path.relpath(ITEMS, REPO), "rates_v2": os.path.relpath(RATES_V2, REPO),
                   "screen_v2": os.path.relpath(SCREEN_V2, REPO)},
        "git_commit": git_commit(), "wall_seconds": round(time.time() - t0, 1),
    }
    res["notes"] = [
        "Part 3 (low group never-finishes vs wrong-answer) is exploratory.",
        "Deviation: the work order says to add columns n_correct_v2 / correct_v2 to the screen files; under "
        "the rule against changing existing results they are written to NEW files screen_v0_v2.jsonl and "
        "screened_rates_v0_v2.csv; screen_v0.jsonl and screened_rates_v0.csv are unchanged.",
        "Ridge alpha grid logspace(-2, 6, 17), a superset of the suggested logspace(-2, 4, 13), fixed before "
        "any run: 4096 standardized features with ~96 training problems need alphas past 1e4 for real shrinkage.",
        "Text for every text baseline is the problem text only; the rest of the W K- / Uk K- prompt is identical "
        "across problems.",
        "Word count and published_rate: 'heldout_linear' is a 1-D least-squares fit on the training fold, "
        "pooled; 'raw_feature' is the Spearman of the raw feature (no fit, sign not flipped).",
        "Part 3 'wrong answer' = a final answer is present in >= 3 of 5 trials; it includes the few correct "
        "low-group trials (count in correct_v2_trials_in_wrong_answer_class).",
        "Stacking: inner out-of-fold scores come from models fit on 4/5 of the outer training fold at the "
        "inner-chosen C (the same inner folds chose C), outer test scores from base models refit on the whole "
        "outer training fold.",
        "Bootstrap CIs hold the pooled out-of-fold predictions fixed and resample problems (no refit).",
        "Pooled out-of-fold scores drop each fold's intercept (ridge: prediction minus the training-fold mean "
        "label; logistic and stacker: x'w without the intercept). Decided on the pure-null synthetic test, "
        "before the real run: with the intercept the pooled ridge Spearman was about -0.2 on null data (the "
        "training-fold mean is anti-correlated with the held-out labels), and the low-group logistic AUROC "
        "was pulled below 0.5. Within-fold rankings are unchanged. The ridge Spearman of the pooled "
        "predictions with the intercept is also reported (pooled_prediction_with_intercept).",
    ]
    pu.write_json(res, a.out)
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    pu.run_main(main)
