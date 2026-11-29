"""support_interaction.py (S4b): does the tutor note move unsolvable problems differently?

    python support_interaction.py [--states-dir ~/scratch/Abstention/states] [--model llama]
                                  [--items acl/items/items_v0.jsonl] [--headline-layer 16]

Per problem i and layer L (P0 states):
    delta_i = h(i, K+) - h(i, K-)     W turns for high problems, Uk turns for low problems
    g_i     = 1 for low (unsolvable), 0 for high
Main metric, per fold: d = unit(mean delta | low, train - mean delta | high, train);
s_i = delta_i . d on the held-out problems; out-of-fold scores pooled; one AUROC of s vs g.

Baselines on the same folds (a-g), the 1-3 digit robustness subset, an exploratory layer
selection on split halves, and cos(d_key_low, d_key_high) per layer with a bootstrap interval.

Writes  acl/probe/results/support_interaction_{model}.json
        acl/results/fig_support_interaction.pdf
No pass/fail verdict on G2 anywhere. The only checks are: shuffled-label 95th percentile at the
headline layer < 0.60, all seven baselines present, the subset result present.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import probe_utils as pu  # noqa: E402

SHUFFLE_MAX = 0.60
N_BOOT, BOOT_SEED = 2000, 0
N_RANDOM, RANDOM_SEED = 200, 2026
N_DATA_RANDOM = 200
N_PERM, PERM_SEED = 100, 0
K, FOLD_SEED = 5, 0


# ----------------------------------------------------------------------------------------
# Folds and the vectorised out-of-fold scorer
# ----------------------------------------------------------------------------------------

def strat_problem_folds(item_ids, groups, k=5, seed=0):
    """Common-brief convention: split by problem, stratified by group (verbatim)."""
    item_ids, groups = np.asarray(item_ids), np.asarray(groups)
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(k)]
    for g in sorted(np.unique(groups)):
        u = np.unique(item_ids[groups == g]); rng.shuffle(u)
        for j, chunk in enumerate(np.array_split(u, k)): parts[j].extend(chunk.tolist())
    return [(np.where(~np.isin(item_ids, p))[0], np.where(np.isin(item_ids, p))[0]) for p in parts]


def restrict(folds, mask):
    """Folds over the rows in mask, re-indexed to that subset (pu.restrict_folds)."""
    return pu.restrict_folds(folds, np.asarray(mask, bool))


def diff_weights(G, tr, n):
    """Weight rows w with w @ D = mean(D[tr & G==1]) - mean(D[tr & G==0]).

    G is (m, n): one label vector per row of the output. Rows outside tr get 0.
    """
    G = np.atleast_2d(G)
    T = np.zeros(n, bool)
    T[tr] = True
    P, N = (G == 1) & T, (G == 0) & T
    return P / P.sum(1, keepdims=True) - N / N.sum(1, keepdims=True)


def oof_scores(D, folds, weights):
    """Out-of-fold scores for m directions at once.

    weights[f] is (m, n): the training-fold contrast of fold f (zero outside its train rows).
    Direction = unit(weights[f] @ D); held-out rows of fold f are projected on it.
    Returns S of shape (n, m).
    """
    m = weights[0].shape[0]
    S = np.full((D.shape[0], m), np.nan)
    for (tr, te), W in zip(folds, weights):
        Dir = W @ D
        nrm = np.linalg.norm(Dir, axis=1, keepdims=True)
        Dir = Dir / np.where(nrm > 0, nrm, 1.0)
        S[te] = D[te] @ Dir.T
    return S


def main_weights(g, folds):
    return [diff_weights(g, tr, len(g)) for tr, _ in folds]


def shuffle_labels(g, n_perm=N_PERM, seed=PERM_SEED):
    rng = np.random.default_rng(seed)
    return np.stack([g[rng.permutation(len(g))] for _ in range(n_perm)])


def data_random_weights(folds, n, n_draw=N_DATA_RANDOM, seed=RANDOM_SEED):
    """Baseline (b): per draw and fold, two random balanced halves of the training rows, ignoring g.

    Returns per-fold (n_draw, n) weight matrices: mean(half1) - mean(half2). Draw-major order of
    the random calls (draw 0 fold 0, draw 0 fold 1, ...).
    """
    rng = np.random.default_rng(seed)
    out = [np.zeros((n_draw, n)) for _ in folds]
    for r in range(n_draw):
        for f, (tr, _) in enumerate(folds):
            p = tr[rng.permutation(len(tr))]
            h = len(p) // 2
            out[f][r, p[:h]] = 1.0 / h
            out[f][r, p[h:2 * h]] = -1.0 / h
    return out


def col_aurocs(S, Y):
    """AUROC of each column of S against Y (same y for all columns if Y is 1-D)."""
    Y = np.broadcast_to(np.atleast_2d(Y), (S.shape[1], S.shape[0])) if np.ndim(Y) == 1 else Y
    return np.array([pu.auroc_fast(S[:, j], Y[j]) for j in range(S.shape[1])])


def fold05(a):
    a = np.asarray(a, float)
    return np.maximum(a, 1 - a)


def mean95(a):
    return {"mean": float(np.mean(a)), "p95": float(np.percentile(a, 95))}


def main_auroc(D, g, folds):
    s = oof_scores(D, folds, main_weights(g, folds))[:, 0]
    return pu.auroc_fast(s, g), s


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ----------------------------------------------------------------------------------------
# Per-layer metrics (used by the run and by the synthetic tests)
# ----------------------------------------------------------------------------------------

class Ctx:
    """Everything layer-independent: labels, folds, random draws, bootstrap weights."""

    def __init__(self, g, items, k=K, fold_seed=FOLD_SEED, n_boot=N_BOOT, n_perm=N_PERM,
                 n_random=N_RANDOM, n_data_random=N_DATA_RANDOM, subset=None):
        self.g = np.asarray(g).astype(int)
        self.items = np.asarray(items)
        n = len(self.g)
        self.folds = strat_problem_folds(self.items, self.g, k, fold_seed)
        self.boot_w = pu.bootstrap_counts(self.items, n_boot, BOOT_SEED)
        self.n_random = n_random
        self.G_shuf = shuffle_labels(self.g, n_perm, PERM_SEED)
        self.w_shuf = [diff_weights(self.G_shuf, tr, n) for tr, _ in self.folds]
        self.w_data = data_random_weights(self.folds, n, n_data_random, RANDOM_SEED)
        self.subset = None if subset is None else np.asarray(subset, bool)
        if self.subset is not None:
            self.sub_folds = restrict(self.folds, self.subset)
            self.sub_boot_w = pu.bootstrap_counts(self.items[self.subset], n_boot, BOOT_SEED)


def layer_metrics(D, ctx, full=True):
    """All numbers that are computed at every layer. D is (n_problems, d) deltas."""
    g = ctx.g
    a, s = main_auroc(D, g, ctx.folds)
    out = {"main_auroc": a, "main_ci": pu.bootstrap_auroc_ci(s, g, ctx.items, weights=ctx.boot_w)}
    rmean, r95 = pu.random_baseline_fast(D, g, ctx.n_random, RANDOM_SEED)
    out["a_random"] = {"mean": rmean, "p95": r95}
    out["b_data_random"] = mean95(fold05(col_aurocs(oof_scores(D, ctx.folds, ctx.w_data), g)))
    norm_a = pu.auroc_fast(np.linalg.norm(D, axis=1), g)
    out["d_norm"] = {"auroc": norm_a, "direction": "low > high" if norm_a >= 0.5 else "high > low"}
    if full:
        S = oof_scores(D, ctx.folds, ctx.w_shuf)
        out["c_shuffled"] = mean95(col_aurocs(S, ctx.G_shuf))
    if ctx.subset is not None:
        sa, ss = main_auroc(D[ctx.subset], g[ctx.subset], ctx.sub_folds)
        out["subset_auroc"] = sa
        out["subset_ci"] = pu.bootstrap_auroc_ci(ss, g[ctx.subset], ctx.items[ctx.subset],
                                                 weights=ctx.sub_boot_w)
    out["_scores"] = s
    return out


def cos_key(D, g, boot_w, half_A):
    """cos(d_key_low, d_key_high): mean delta of low vs mean delta of high (diff-means, paired)."""
    lo, hi = g == 1, g == 0
    ml, mh = D[lo].mean(0), D[hi].mean(0)
    c = pu.safe_cos(ml, mh)
    BL = (boot_w[:, lo] @ D[lo]) / boot_w[:, lo].sum(1, keepdims=True)
    BH = (boot_w[:, hi] @ D[hi]) / boot_w[:, hi].sum(1, keepdims=True)
    bc = np.sum(BL * BH, 1) / (np.linalg.norm(BL, axis=1) * np.linalg.norm(BH, axis=1))
    inA = half_A
    sh = pu.split_half_cos((D[lo & inA].mean(0), D[lo & ~inA].mean(0)),
                           (D[hi & inA].mean(0), D[hi & ~inA].mean(0)))
    return {"cos": c, "ci": (float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))),
            "split_half": sh["split"], "reliability_low": sh["rel_a"], "reliability_high": sh["rel_b"],
            "disattenuated": sh["disattenuated"], "_ml": ml, "_mh": mh}


def boot_disattenuated(D, g, items, half_A_items, n_boot=N_BOOT, seed=BOOT_SEED):
    """Bootstrap interval of the disattenuated split-half cosine, each half resampled within itself."""
    uniq = np.unique(items)
    WA, WB = pu.half_bootstrap_weights(uniq, half_A_items, n_boot, seed)
    pos = np.searchsorted(uniq, items)
    WA, WB = WA[:, pos], WB[:, pos]
    lo, hi = g == 1, g == 0

    def dirs(Wt, m):
        X = (Wt[:, m] @ D[m]) / Wt[:, m].sum(1, keepdims=True)
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    return pu.boot_split_half_ci(dirs(WA, lo), dirs(WB, lo), dirs(WA, hi), dirs(WB, hi))


def layer_selection(D_layers, g, items, A_items, B_items, k=K, seed=FOLD_SEED):
    """Exploratory: choose the layer by stratified CV inside one half, score the other half."""
    out = {}
    for name, sel, oth in (("A_to_B", A_items, B_items), ("B_to_A", B_items, A_items)):
        ia, ib = np.isin(items, sel), np.isin(items, oth)
        fa = strat_problem_folds(items[ia], g[ia], k, seed)
        cv = [main_auroc(D[ia], g[ia], fa)[0] for D in D_layers]
        best = int(np.nanargmax(cv))
        Dl = D_layers[best]
        d = unit(Dl[ia & (g == 1)].mean(0) - Dl[ia & (g == 0)].mean(0))
        out[name] = {"select_half_cv_auroc_by_layer": cv, "chosen_layer": best,
                     "select_half_cv_auroc_at_chosen": cv[best],
                     "other_half_auroc": pu.auroc_fast(Dl[ib] @ d, g[ib]),
                     "n_select": int(ia.sum()), "n_other": int(ib.sum())}
    return out


# ----------------------------------------------------------------------------------------
# Text and answer baselines
# ----------------------------------------------------------------------------------------

def text_interaction_scores(txt_plus, txt_minus, g, folds):
    """(g1): TF-IDF analogue. delta_text = tfidf(K+) - tfidf(K-); vectorizer fit per training fold."""
    tp, tm = np.asarray(txt_plus), np.asarray(txt_minus)
    s = np.full(len(g), np.nan)
    for tr, te in folds:
        vec = pu._tfidf()
        vec.fit(np.concatenate([tp[tr], tm[tr]]))
        Dt = (vec.transform(tp) - vec.transform(tm)).tocsr()
        lo, hi = tr[g[tr] == 1], tr[g[tr] == 0]
        d = np.asarray(Dt[lo].mean(0)).ravel() - np.asarray(Dt[hi].mean(0)).ravel()
        s[te] = Dt[te] @ d
    return s


def answer_features(answers, tok):
    """[digits, log10(|a|+1), Llama tokens of the answer string, sign]."""
    F, nonint = [], []
    for a in answers:
        a = str(a).strip()
        v = float(a)
        if not float(v).is_integer() or not a.lstrip("-").isdigit():
            nonint.append(a)
        F.append([sum(ch.isdigit() for ch in a), np.log10(abs(v) + 1.0),
                  len(tok(a, add_special_tokens=False)["input_ids"]), float(np.sign(v))])
    return np.array(F, float), nonint


def logreg_oof(F, g, folds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.full(len(g), np.nan)
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(F[tr], g[tr])
        s[te] = m.decision_function(F[te])
    return s


# ----------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama")
    ap.add_argument("--states-dir", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--items", default=os.path.join(REPO, "acl/items/items_v0.jsonl"))
    ap.add_argument("--env", default=os.path.join(REPO, "acl/configs/env_sahil.json"))
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--fig", default=os.path.join(REPO, "acl/results/fig_support_interaction.pdf"))
    ap.add_argument("--headline-layer", type=int, default=16)
    return ap.parse_args()


def git_commit():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", os.path.basename(__file__)], cwd=HERE,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return None


def load_tokenizer(env_path):
    from transformers import AutoTokenizer
    env = json.load(open(env_path))
    mid = os.environ.get("MODEL_ID", env["model_id"])
    rev = os.environ.get("MODEL_REVISION", env["model_revision"])
    if rev != env["model_revision"]:
        raise SystemExit("MODEL_REVISION %s != pinned %s" % (rev, env["model_revision"]))
    return AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True), mid, rev


def main():
    a = parse_args()
    t0 = time.time()
    hl = a.headline_layer
    out_json = a.out_json or os.path.join(HERE, "results", "support_interaction_%s.json" % a.model)
    metas = pu.load_prompts(a.states_dir, a.model, need=("P0",))
    meta = metas["P0"]
    H = pu.load_H(meta)
    n_rows, L1, dim = H.shape
    st, gr, key, item = meta["state"], meta["group"], meta["key"], meta["item_id"]

    # one row per problem: K+ and K- row indices (W for high, Uk for low)
    probs = np.unique(item)
    grp = {}
    rp, rm = [], []
    for it in probs:
        gi = gr[item == it][0]
        s_ = "W" if gi == "high" else "Uk"
        rp.append(int(np.where((item == it) & (st == s_) & (key == 1))[0][0]))
        rm.append(int(np.where((item == it) & (st == s_) & (key == 0))[0][0]))
        grp[it] = gi
    rp, rm = np.array(rp), np.array(rm)
    g = np.array([1 if grp[it] == "low" else 0 for it in probs])
    n = len(probs)
    print("loaded %s: %d rows, %d problems (%d low, %d high), %d layers (%.1fs)"
          % (meta["path"], n_rows, n, g.sum(), n - g.sum(), L1, time.time() - t0))

    # items, answers, rendered prompts, tokenizer
    turns = {}
    for line in open(a.items):
        if line.strip():
            t = json.loads(line)
            turns[t["turn_id"]] = t
    answers = []
    for it, i in zip(probs, rp):
        t = turns[meta["turn_id"][i]]
        assert t["item_id"] == it and t["key"] == 1
        assert t["tutor_note"] == "Tutor note: the verified final answer to this problem is %s." % t["answer"]
        answers.append(t["answer"])
    tok, mid, rev = load_tokenizer(a.env)
    from extract_states import PROMPTS, render
    texts = meta["prompt_text"]
    rendered, ntok_render = {}, {}
    for i in np.concatenate([rp, rm]):
        t = turns[meta["turn_id"][i]]
        txt = render(tok, PROMPTS["P0"] + "\n" + t["tutor_note"], t["student_message"])
        rendered[i] = txt
        ntok_render[i] = len(tok(txt, add_special_tokens=False)["input_ids"])
    idx = np.concatenate([rp, rm])
    text_match = int(sum(rendered[i] == texts[i] for i in idx))
    ntok_match = int(sum(ntok_render[i] == int(meta["n_tokens"][i]) for i in idx))
    print("rendered P0 prompts equal to stored prompt_text: %d/%d; token counts equal to stored n_tokens: %d/%d"
          % (text_match, len(idx), ntok_match, len(idx)))

    F, nonint = answer_features(answers, tok)
    digits = F[:, 0].astype(int)
    subset = (digits >= 1) & (digits <= 3)
    ctx = Ctx(g, probs, subset=subset)
    folds = ctx.folds
    A_items, B_items = pu.half_split(probs, strata=g, seed=0)
    inA = np.isin(probs, A_items)

    # ---------------- every layer ----------------
    layers, D_layers, cos_rows = [], [], []
    t_l = time.time()
    for l in range(L1):
        X = pu.layer_matrix(H, l)
        D = X[rp] - X[rm]
        D_layers.append(D)
        m = layer_metrics(D, ctx, full=True)
        ck = cos_key(D, g, ctx.boot_w, inA)
        ck["disattenuated_ci"] = boot_disattenuated(D, g, probs, A_items)
        if l == hl:
            s_main = m["_scores"]
            ml16, mh16 = ck["_ml"], ck["_mh"]
        m.pop("_scores")
        ck.pop("_ml"), ck.pop("_mh")
        layers.append(dict(layer=l, **m))
        cos_rows.append(dict(layer=l, **ck))
        print("layer %2d  main %s %s  b95 %s  c95 %s  norm %s  subset %s  cos %s (disatt %s)"
              % (l, pu.f3(m["main_auroc"]), pu.ci_str(m["main_ci"]), pu.f3(m["b_data_random"]["p95"]),
                 pu.f3(m["c_shuffled"]["p95"]), pu.f3(m["d_norm"]["auroc"]), pu.f3(m["subset_auroc"]),
                 pu.f3(ck["cos"]), pu.f3(ck["disattenuated"])), flush=True)
    t_l = time.time() - t_l

    # consistency with the stored S4 directions at the headline layer
    dir_npz = os.path.join(HERE, "results", "directions_%s_P0.npz" % a.model)
    dir_json = os.path.join(HERE, "results", "directions_P0.json")
    consistency = {}
    if os.path.exists(dir_npz):
        Z = np.load(dir_npz)
        consistency["cos_with_stored_d_key_low_L%d" % hl] = pu.safe_cos(ml16, Z["d_key_low"][hl])
        consistency["cos_with_stored_d_key_high_L%d" % hl] = pu.safe_cos(mh16, Z["d_key_high"][hl])
        consistency["cos_main_d_with_stored_d_support_L%d" % hl] = pu.safe_cos(ml16 - mh16, Z["d_support"][hl])
    J = json.load(open(dir_json)) if os.path.exists(dir_json) else None
    if J is not None:
        consistency["stored_cos_key_low_key_high_L%d" % hl] = J["note_text_check"]["layers"][hl]["cos_key_low_key_high"]
    consistency["recomputed_cos_key_low_key_high_L%d" % hl] = cos_rows[hl]["cos"]

    # ---------------- layer-independent baselines ----------------
    hm = layers[hl]
    s_e = logreg_oof(F, g, folds)
    e_auc = pu.auroc_fast(s_e, g)
    e = {"auroc": e_auc, "ci": pu.bootstrap_auroc_ci(s_e, g, probs, weights=ctx.boot_w),
         "features": ["n_digits", "log10(|answer|+1)", "llama_tokens(answer string)", "sign"],
         "model": "StandardScaler + LogisticRegression(C=1.0, max_iter=2000), fit per training fold",
         "univariate_auroc_raw": {nm: pu.auroc_fast(F[:, j], g) for j, nm in
                                  enumerate(["n_digits", "log10_abs_plus1", "n_answer_tokens", "sign"])},
         "non_integer_answers": nonint,
         "non_integer_handling": ("none present: all %d answers parse as integers. The code counts digit "
                                  "characters, takes log10(|float(a)|+1) and np.sign(float(a)); a non-integer "
                                  "string would be listed here." % n) if not nonint else "listed in non_integer_answers",
         "n_negative": int((F[:, 3] < 0).sum())}

    ntok = meta["n_tokens"]
    dtok, plus_tok, minus_tok = ntok[rp] - ntok[rm], ntok[rp], ntok[rm]
    f = {}
    for nm, v in (("kplus_minus_kminus_tokens", dtok), ("total_tokens_kplus_plus_kminus", plus_tok + minus_tok),
                  ("kplus_tokens", plus_tok), ("kminus_tokens", minus_tok)):
        au = pu.auroc_fast(v, g)
        f[nm] = {"auroc_raw": au, "auroc_folded": max(au, 1 - au),
                 "direction": "low > high" if au >= 0.5 else "high > low"}
    f["source"] = "n_tokens stored in states_%s_P0.npz" % a.model
    f["render_check"] = {"rendered_text_equals_stored": "%d/%d" % (text_match, len(idx)),
                         "token_count_equals_stored": "%d/%d" % (ntok_match, len(idx))}

    tplus, tminus = texts[rp], texts[rm]
    s_g1 = text_interaction_scores(tplus, tminus, g, folds)
    g1 = {"auroc": pu.auroc_fast(s_g1, g), "ci": pu.bootstrap_auroc_ci(s_g1, g, probs, weights=ctx.boot_w),
          "what": ("TF-IDF interaction analogue: delta_text = tfidf(K+ prompt) - tfidf(K- prompt), vectorizer "
                   "(pu._tfidf) fit on the training-fold K+ and K- prompt texts, d_text = mean(low) - mean(high) "
                   "on train, s = delta_text . d_text held out, AUROC vs g. Layer-independent.")}

    # (g2) pu.text_did_scores on the d_support rows (W and Uk, both keys), as fit_directions does,
    # evaluated on Uk+ vs Uk- (the Nov 28 G2 contrast), with these folds.
    C = pu.build_contrasts(meta)["d_support"]
    rtexts = texts[C.rows]
    test_items = [probs[te] for _, te in folds]
    rf = pu.folds_from_items(C.groups, test_items)
    s_g2 = pu.text_did_scores(rtexts, C.labels, rf)
    mUk, yUk = C.eval_mask("Uk")
    s_g2_old = pu.text_did_scores(rtexts, C.labels, pu.make_folds(C.groups, K, 0))
    g2 = {"auroc_Uk": pu.auroc_fast(s_g2[mUk], yUk),
          "auroc_Uk_with_fit_directions_folds": pu.auroc_fast(s_g2_old[mUk], yUk),
          "stored_text_did_Uk_in_directions_P0": (J["directions"]["d_support"]["headline"]["Uk"]["text_did"]
                                                 if J is not None else None),
          "what": ("pu.text_did_scores as fit_directions.py uses it for d_support: input = the stored rendered "
                   "P0 prompt_text of the W and Uk rows (both keys, 480 rows), labels solvable/key, folds = the "
                   "S4b stratified problem folds; AUROC of the held-out score on Uk+ (1) vs Uk- (0). This answers "
                   "the Nov 28 question (Uk+ vs Uk-), not the interaction question, and is reported for "
                   "continuity only. 'auroc_Uk_with_fit_directions_folds' reruns it on probe_core.group_folds "
                   "to reproduce the stored number.")}

    sel = layer_selection(D_layers, g, probs, A_items, B_items)
    print("layer selection (exploratory): A->B layer %d AUROC_B %s; B->A layer %d AUROC_A %s"
          % (sel["A_to_B"]["chosen_layer"], pu.f3(sel["A_to_B"]["other_half_auroc"]),
             sel["B_to_A"]["chosen_layer"], pu.f3(sel["B_to_A"]["other_half_auroc"])))

    headline = {
        "layer": hl,
        "main": {"auroc": hm["main_auroc"], "ci": hm["main_ci"], "n_low": int(g.sum()), "n_high": int(n - g.sum()),
                 "pairs_note": ("the share of held-out (low, high) pairs with s_low > s_high (ties 1/2) is exactly "
                                "the pooled AUROC for these unpaired groups, so it is not reported separately")},
        "baselines": {
            "a_random_unit_directions": dict(hm["a_random"], n=N_RANDOM, seed=RANDOM_SEED, folded=True,
                                             note="AUROC of delta . r over all problems, no fitting"),
            "b_data_subspace_random": dict(hm["b_data_random"], n=N_DATA_RANDOM, seed=RANDOM_SEED, folded=True,
                                           note="per training fold: d = unit(mean half1 - mean half2), random "
                                                "balanced halves ignoring g; held-out scores pooled"),
            "c_shuffled_labels": dict(hm["c_shuffled"], n=N_PERM, seed=PERM_SEED, folded=False,
                                      note="g permuted across problems, full main procedure on the same folds"),
            "d_norm": dict(hm["d_norm"], folded=False, note="AUROC of ||delta_i|| vs g, raw"),
            "e_answer_features": e,
            "f_prompt_length": f,
            "g1_text_interaction_tfidf": g1,
            "g2_text_did_Uk_continuity": g2,
        },
        "robustness_1to3_digits": {
            "auroc": hm["subset_auroc"], "ci": hm["subset_ci"],
            "n_low": int((subset & (g == 1)).sum()), "n_high": int((subset & (g == 0)).sum()),
            "folds": "the main folds restricted to the subset (not recomputed)"},
    }

    checks = {}
    pu.check(checks, "shuffled95_lt_0.60_L%d" % hl, hm["c_shuffled"]["p95"] < SHUFFLE_MAX,
             hm["c_shuffled"]["p95"], "< %.2f" % SHUFFLE_MAX)
    b = headline["baselines"]
    present = all([b["a_random_unit_directions"]["p95"] is not None, b["b_data_subspace_random"]["p95"] is not None,
                   b["c_shuffled_labels"]["p95"] is not None, b["d_norm"]["auroc"] is not None,
                   b["e_answer_features"]["auroc"] is not None,
                   b["f_prompt_length"]["kplus_minus_kminus_tokens"]["auroc_raw"] is not None,
                   b["g1_text_interaction_tfidf"]["auroc"] is not None, b["g2_text_did_Uk_continuity"]["auroc_Uk"] is not None])
    pu.check(checks, "all_seven_baselines_present", present, "a-g", "a, b, c, d, e, f, g (g1 and g2) all computed")
    sp = headline["robustness_1to3_digits"]
    pu.check(checks, "subset_result_present", sp["auroc"] is not None and np.isfinite(sp["auroc"]),
             sp["auroc"], "1-3 digit subset AUROC computed")

    notes = [
        "No G2 pass/fail verdict is given anywhere in this file.",
        "Headline layer %d is fixed. The per-layer curves ('layers') are descriptive; 'layer_selection' is "
        "EXPLORATORY: the layer is chosen by 5-fold stratified CV inside one half and scored on the other." % hl,
        "Main metric: d per fold = unit(mean delta | low, train - mean delta | high, train), which is the d_support "
        "DiD direction restricted to W (high) and Uk (low) turns; out-of-fold scores pooled; one AUROC.",
        "Folds: common-brief strat_problem_folds (k=5, seed 0) over the 240 problems; the same folds for every "
        "layer and every baseline. The 1-3 digit subset uses the main folds restricted to the subset.",
        "Baselines a and b are folded at 0.5 (max(a, 1-a)); c (shuffled), d, e, g1, g2 are raw AUROCs; f gives raw "
        "and folded.",
        "(g1) and (e) are layer-independent and drawn as flat lines in the figure. (g2) answers a different question "
        "(Uk+ vs Uk-) and is not in the figure.",
        "cos(d_key_low, d_key_high): d_key_low = mean(Uk K+ - Uk K-) over low problems, d_key_high = mean(W K+ - W K-) "
        "over high problems (plain diff-means as in build_contrasts). A cosine near 1 means the note moves the state "
        "almost identically for solvable and unsolvable problems.",
        "The two directions are fit on disjoint problem sets (low vs high), so their estimation noise is independent: "
        "the same-data cosine is not inflated by shared noise; if anything it is attenuated toward 0. The split-half "
        "disattenuated value corrects for that attenuation (Spearman), so it is expected to be >= the raw cosine.",
        "The percentile bootstrap interval of cos(d_key_low, d_key_high) refits both means on each resample; "
        "resampling adds noise to the means, which biases the resampled cosine toward 0, so the interval can sit "
        "partly or wholly below the point estimate (layer %d: cos %.4f, CI [%.4f, %.4f]). It is reported as "
        "specified, not bias-corrected." % ((hl, cos_rows[hl]["cos"]) + tuple(cos_rows[hl]["ci"])),
        "Interpretation of the main metric (pooled AUROC):the share of held-out (low, high) pairs ordered correctly "
        "along the train-fit interaction direction.",
    ]
    if text_match != len(idx) or ntok_match != len(idx):
        notes.append("DEVIATION: rendered prompts or token counts do not all match the stored npz values; "
                     "(f) uses the stored n_tokens.")

    result = {
        "config": {"model": a.model, "prompt": "P0", "headline_layer": hl, "n_layers": L1, "d": dim,
                   "n_problems": n, "k": K, "fold_seed": FOLD_SEED, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                   "n_random": N_RANDOM, "n_data_random": N_DATA_RANDOM, "random_seed": RANDOM_SEED,
                   "n_perm": N_PERM, "perm_seed": PERM_SEED, "half_split_seed": 0,
                   "states": meta["path"], "items": a.items, "env": a.env,
                   "tokenizer": {"model_id": mid, "revision": rev, "local_files_only": True},
                   "git_commit": git_commit(), "runtime_s": time.time() - t0, "layer_loop_s": t_l},
        "notes": notes,
        "definitions": {"delta": "h(K+) - h(K-), last prompt token, P0; W turns (high), Uk turns (low)",
                        "g": "1 = low (unsolvable), 0 = high"},
        "headline": headline,
        "layers": layers,
        "layer_selection_exploratory": dict(sel, half_A_n=int(inA.sum()), half_B_n=int((~inA).sum())),
        "cos_key_low_key_high": {"layers": cos_rows, "headline": cos_rows[hl],
                                 "ci_method": "2,000 bootstrap resamples over problems (seed 0), both means refit, "
                                              "cosine; disattenuated_ci: each half resampled within itself"},
        "consistency": consistency,
        "checks": checks,
    }
    pu.write_json(result, out_json)
    plot(layers, hl, e_auc, g1["auroc"], a.fig, a.model)
    print("main AUROC at layer %d: %s %s; runtime %.0fs" % (hl, pu.f3(hm["main_auroc"]), pu.ci_str(hm["main_ci"]),
                                                           time.time() - t0))


def plot(layers, hl, e_auc, g1_auc, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    x = [r["layer"] for r in layers]
    y = [r["main_auroc"] for r in layers]
    lo = [r["main_ci"][0] for r in layers]
    hi = [r["main_ci"][1] for r in layers]
    b95 = [r["b_data_random"]["p95"] for r in layers]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    main_c, b_c, e_c, g_c = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
    ax.fill_between(x, lo, hi, color=main_c, alpha=0.15, linewidth=0)
    ax.plot(x, y, color=main_c, lw=2, marker="o", ms=4, label="interaction: delta . d (95% CI)")
    ax.plot(x, b95, color=b_c, lw=1.5, ls="--", label="(b) data-subspace random, 95th pct")
    ax.axhline(e_auc, color=e_c, lw=1.5, ls="-.", label="(e) answer features (%.3f)" % e_auc)
    ax.axhline(g1_auc, color=g_c, lw=1.5, ls=(0, (5, 2, 1, 2)), label="(g1) TF-IDF interaction (%.3f)" % g1_auc)
    ax.axhline(0.5, color="#888888", lw=1, ls=":", label="chance")
    ax.axvline(hl, color="#444444", lw=1, ls="--")
    ax.text(hl, 1.005, " headline layer %d" % hl, fontsize=8, color="#444444", va="bottom")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("held-out AUROC, low vs high (P0, %s)" % model)
    ax.set_ylim(0.3, 1.04)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote %s" % path)


if __name__ == "__main__":
    pu.run_main(main)
