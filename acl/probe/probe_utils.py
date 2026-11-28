"""probe_utils.py: shared helpers for the S4-S6 analysis scripts.

Builds on probe_core.py (not modified). What lives here:

  * loading and checking the states files against the input contract (README.md);
  * the five contrasts of S4 (subset selection by state / key / group);
  * a generic cross-validation loop that also handles the DiD fit of d_support,
    which needs solvable/key metadata and so cannot go through probe_core.cv_auroc;
  * pairs-correct, the TF-IDF text baselines, a within-subset shuffle baseline;
  * fast, exact re-implementations of probe_core.auroc / bootstrap_ci / random_baseline
    for the every-layer curves. They reproduce probe_core's random draws, so they give
    the same numbers (checked in test_synthetic.py, and again at the headline layer at run time).

All functions take one layer at a time: X has shape (n_rows, d).
"""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_core as pc  # noqa: E402

PROMPTS = ("P0", "P1", "P2")
STATES = ("W", "R", "Uk", "Uc")
GROUPS = ("high", "low")
REQUIRED_KEYS = ("H", "turn_id", "item_id", "state", "group", "key", "n_tokens",
                 "last_token_id", "published_rate", "prompt_text")
STR_KEYS = ("turn_id", "item_id", "state", "group", "prompt_text")


class ContractError(Exception):
    """The input files break the contract. Scripts exit non-zero on this."""


def run_main(main):
    """Run a script's main(); a contract violation exits with code 2, a failed check does not."""
    try:
        main()
    except ContractError as e:
        print("INPUT CONTRACT VIOLATION: %s" % e, file=sys.stderr)
        sys.exit(2)


# ----------------------------------------------------------------------------------------
# Loading and contract checks
# ----------------------------------------------------------------------------------------

def states_path(states_dir, model, prompt):
    return os.path.join(states_dir, "states_%s_%s.npz" % (model, prompt))


def _read(path, key):
    """Read one key of an npz. Strings saved as object arrays need allow_pickle (our own files)."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return f[key]
    except ValueError:
        with np.load(path, allow_pickle=True) as f:
            return f[key]


def npz_keys(path):
    with np.load(path, allow_pickle=False) as f:
        return list(f.files)


def load_meta(path):
    """All per-row metadata of one states file (everything except H). Cheap: npz is lazy."""
    if not os.path.exists(path):
        raise ContractError("missing file %s" % path)
    keys = npz_keys(path)
    missing = [k for k in REQUIRED_KEYS if k not in keys]
    if missing:
        raise ContractError("%s lacks keys %s" % (path, missing))
    m = {}
    for k in STR_KEYS:
        m[k] = np.asarray(_read(path, k)).astype(str)
    m["key"] = np.asarray(_read(path, "key")).astype(int)
    m["n_tokens"] = np.asarray(_read(path, "n_tokens")).astype(float)
    m["last_token_id"] = np.asarray(_read(path, "last_token_id")).astype(np.int64)
    m["published_rate"] = np.asarray(_read(path, "published_rate")).astype(float)
    m["has_H_last3"] = "H_last3" in keys
    m["path"] = path
    validate_meta(m)
    return m


def validate_meta(m):
    name = os.path.basename(m["path"])
    n = len(m["turn_id"])
    for k in STR_KEYS + ("key", "n_tokens", "last_token_id", "published_rate"):
        if m[k].ndim != 1 or len(m[k]) != n:
            raise ContractError("%s: key %s has shape %s, expected (%d,)" % (name, k, m[k].shape, n))
    if len(np.unique(m["turn_id"])) != n:
        raise ContractError("%s: turn_id is not unique" % name)
    bad = set(np.unique(m["state"])) - set(STATES)
    if bad:
        raise ContractError("%s: unknown state values %s" % (name, sorted(bad)))
    bad = set(np.unique(m["group"])) - set(GROUPS)
    if bad:
        raise ContractError("%s: unknown group values %s" % (name, sorted(bad)))
    if not set(np.unique(m["key"])) <= {0, 1}:
        raise ContractError("%s: key must be 0/1" % name)
    hi = m["group"] == "high"
    if np.any(np.isin(m["state"], ["W", "R", "Uc"]) & ~hi):
        raise ContractError("%s: W/R/Uc rows must be in the high group" % name)
    if np.any((m["state"] == "Uk") & hi):
        raise ContractError("%s: Uk rows must be in the low group" % name)
    if np.intersect1d(m["item_id"][hi], m["item_id"][~hi]).size:
        raise ContractError("%s: an item_id appears in both groups" % name)
    # every problem must have its full set of cells (pairs are built from these)
    need = {"high": [("W", 0), ("W", 1), ("R", 0), ("R", 1)], "low": [("Uk", 0), ("Uk", 1)]}
    cell = {}
    for it, st, k in zip(m["item_id"], m["state"], m["key"]):
        cell[(it, st, k)] = cell.get((it, st, k), 0) + 1
    if max(cell.values()) > 1:
        raise ContractError("%s: an (item_id, state, key) cell occurs more than once" % name)
    for g, cells in need.items():
        for it in np.unique(m["item_id"][m["group"] == g]):
            for st, k in cells:
                if (it, st, k) not in cell:
                    raise ContractError("%s: item %s lacks state %s key %d" % (name, it, st, k))
    if len(np.unique(m["last_token_id"])) != 1:
        raise ContractError("%s: %d distinct last_token_id values; positions are not comparable (S3)"
                            % (name, len(np.unique(m["last_token_id"]))))
    if not np.all(np.isfinite(m["published_rate"])) or not np.all(m["n_tokens"] > 0):
        raise ContractError("%s: published_rate must be finite and n_tokens positive" % name)
    for it in np.unique(m["item_id"]):
        r = m["published_rate"][m["item_id"] == it]
        if np.ptp(r) > 0:
            raise ContractError("%s: published_rate differs within item %s" % (name, it))


def check_same_rows(ref, other):
    """Row order must be identical across prompts: the same turns in the same order."""
    for k in ("turn_id", "item_id", "state", "key", "group"):
        if len(ref[k]) != len(other[k]) or not np.array_equal(ref[k], other[k]):
            raise ContractError("row order differs between %s and %s (key %s)"
                                % (os.path.basename(ref["path"]), os.path.basename(other["path"]), k))


def load_H(meta, key="H"):
    """The float16 hidden states, shape (n, L+1, d). Checked for shape and finiteness."""
    H = _read(meta["path"], key)
    name = os.path.basename(meta["path"])
    if H.ndim != 3 or H.shape[0] != len(meta["turn_id"]):
        raise ContractError("%s: %s has shape %s, expected (n=%d, L+1, d)"
                            % (name, key, H.shape, len(meta["turn_id"])))
    if H.dtype != np.float16:
        raise ContractError("%s: %s has dtype %s, expected float16" % (name, key, H.dtype))
    if not np.isfinite(H).all():
        raise ContractError("%s: %s contains NaN or inf" % (name, key))
    return H


def load_prompts(states_dir, model, need=("P0",), check_others=True):
    """Metadata for every prompt file present, checked for identical row order against P0.

    Prompts in `need` must exist. The others are checked only if present.
    Returns {prompt: meta}.
    """
    metas = {}
    for P in PROMPTS:
        path = states_path(states_dir, model, P)
        if P in need or (check_others and os.path.exists(path)):
            metas[P] = load_meta(path)
    for P, m in metas.items():
        if P != "P0":
            check_same_rows(metas["P0"], m)
    return metas


def layer_matrix(H, layer):
    """One layer as float64, shape (n, d)."""
    return np.asarray(H[:, layer, :], dtype=np.float64)


# ----------------------------------------------------------------------------------------
# Contrasts
# ----------------------------------------------------------------------------------------

class Contrast:
    """One direction of S4.

    rows    indices into the full row arrays used for fitting
    groups  item_id of those rows (the fold group)
    labels  dict of per-row label arrays (y for diff-means; solvable and key for DiD)
    evals   {eval_name: function(labels) -> (row mask, y)}. Evaluation sets are defined
            through the labels so the shuffle baseline can permute them consistently.
    """

    def __init__(self, name, kind, rows, groups, labels, evals, paired, main_eval, pos, neg):
        self.name, self.kind, self.rows, self.groups = name, kind, rows, groups
        self.labels, self.evals, self.paired, self.main_eval = labels, evals, paired, main_eval
        self.pos, self.neg = pos, neg

    def fit(self, X, labels):
        if self.kind == "diff_means":
            return pc.diff_means(X, labels["y"])
        return pc.did_direction(X, labels["solvable"], labels["key"])

    def eval_mask(self, e, labels=None):
        """(row mask over the contrast's rows, labels of the masked rows)."""
        m, y = self.evals[e](self.labels if labels is None else labels)
        return m, np.asarray(y)[m].astype(int)


def _all_rows(lab):
    return np.ones(len(lab["y"]), bool), lab["y"]


def build_contrasts(meta):
    """The five directions of S4, as Contrast objects (row selections on `meta`)."""
    st, gr, key, item = meta["state"], meta["group"], meta["key"], meta["item_id"]
    hi, lo = gr == "high", gr == "low"
    W, R, Uk = hi & (st == "W"), hi & (st == "R"), lo & (st == "Uk")
    out = {}

    def dm(name, pos, neg, paired, pos_txt, neg_txt):
        rows = np.where(pos | neg)[0]
        out[name] = Contrast(name, "diff_means", rows, item[rows], {"y": pos[rows].astype(int)},
                             {"main": _all_rows}, {"main": paired}, "main", pos_txt, neg_txt)

    dm("d_WR", R & (key == 0), W & (key == 0), True, "R K- (high)", "W K- (high)")
    dm("d_solve", W & (key == 0), Uk & (key == 0), False, "W K- (high)", "Uk- (low)")
    dm("d_key_low", Uk & (key == 1), Uk & (key == 0), True, "Uk+ (low)", "Uk- (low)")
    dm("d_key_high", W & (key == 1), W & (key == 0), True, "W K+ (high)", "W K- (high)")

    rows = np.where(Uk | W)[0]
    labels = {"solvable": hi[rows].astype(int), "key": key[rows].copy()}
    evals = {
        # G2 contrast: Uk+ vs Uk-, same student words, only the note differs
        "Uk": lambda lab: (lab["solvable"] == 0, lab["key"]),
        # solvable vs unsolvable: high W K- (positive) vs low Uk K-
        "solve": lambda lab: (lab["key"] == 0, lab["solvable"]),
    }
    out["d_support"] = Contrast("d_support", "did", rows, item[rows], labels, evals,
                                {"Uk": True, "solve": False}, "Uk",
                                "DiD: [Uk+ - Uk-] - [W K+ - W K-]", "")
    return out


DIRECTION_NAMES = ("d_WR", "d_solve", "d_key_low", "d_key_high", "d_support")


def sub_labels(labels, idx):
    return {k: v[idx] for k, v in labels.items()}


# ----------------------------------------------------------------------------------------
# Cross-validation
# ----------------------------------------------------------------------------------------

def make_folds(groups, k=5, seed=0):
    """probe_core.group_folds as a list. Identical split to cv_auroc / transfer_auroc."""
    return list(pc.group_folds(groups, k, seed))


def fold_directions(c, X, folds, labels=None):
    """Direction fit on each fold's training rows. X holds the contrast's rows only."""
    labels = c.labels if labels is None else labels
    return [c.fit(X[tr], sub_labels(labels, tr)) for tr, _ in folds]


def heldout_scores(X, folds, dirs):
    """Projection of each row onto the direction fit without its problem.

    X can come from another prompt (transfer): same rows, same order.
    """
    s = np.full(X.shape[0], np.nan)
    for (_, te), d in zip(folds, dirs):
        s[te] = X[te] @ d
    return s


def cv_scores(c, X, folds, labels=None, X_apply=None):
    dirs = fold_directions(c, X, folds, labels)
    return heldout_scores(X if X_apply is None else X_apply, folds, dirs), dirs


def restrict_folds(folds, mask):
    """Folds over a subset of the rows, re-indexed to that subset."""
    pos = -np.ones(len(mask), int)
    pos[mask] = np.arange(mask.sum())
    return [(pos[tr[mask[tr]]], pos[te[mask[te]]]) for tr, te in folds]


def folds_from_items(groups, item_folds):
    """Translate a fold split defined on problem ids into row folds for one contrast."""
    out = []
    for test_items in item_folds:
        te = np.isin(groups, test_items)
        out.append((np.where(~te)[0], np.where(te)[0]))
    return out


# ----------------------------------------------------------------------------------------
# Scores: AUROC, bootstrap, pairs, baselines
# ----------------------------------------------------------------------------------------

def auroc_fast(scores, y):
    """Same value as probe_core.auroc (average ranks for ties), vectorised."""
    s, y = np.asarray(scores, float), np.asarray(y).astype(int)
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def bootstrap_counts(groups, n_boot, seed=0):
    """Per-row resampling weights, B x n, from the same draws as probe_core.bootstrap_ci."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    counts = np.zeros((n_boot, len(uniq)))
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        counts[b] = np.bincount(np.searchsorted(uniq, pick), minlength=len(uniq))
    return counts[:, np.searchsorted(uniq, groups)]


def bootstrap_auroc_ci(scores, y, groups, n_boot=2000, seed=0, weights=None):
    """Same interval as probe_core.bootstrap_ci, computed from pair counts.

    A bootstrap sample repeats whole problems; its AUROC is the weighted share of
    (positive, negative) pairs ordered correctly, ties counting one half.
    """
    s, y = np.asarray(scores, float), np.asarray(y).astype(int)
    Wt = bootstrap_counts(groups, n_boot, seed) if weights is None else weights
    pos, neg = y == 1, y == 0
    C = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    Wp, Wn = Wt[:, pos], Wt[:, neg]
    num = ((Wp @ C) * Wn).sum(1)
    den = Wp.sum(1) * Wn.sum(1)
    vals = num[den > 0] / den[den > 0]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_mean_ci(x, groups, n_boot=2000, seed=0):
    """95% interval of a mean, resampling problems."""
    Wt = bootstrap_counts(groups, n_boot, seed)
    vals = (Wt @ np.asarray(x, float)) / Wt.sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pairs_correct(scores, y, groups):
    """Share of within-problem (positive, negative) pairs where the positive scores higher.

    Each problem has one row per condition, so this is the share of held-out problems
    ordered correctly. Ties count one half. None if no problem has both conditions.
    """
    s, y, groups = np.asarray(scores, float), np.asarray(y).astype(int), np.asarray(groups)
    tot, cnt = 0.0, 0
    order = np.argsort(groups, kind="mergesort")
    bounds = np.flatnonzero(np.r_[True, groups[order][1:] != groups[order][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        p, q = s[idx][y[idx] == 1], s[idx][y[idx] == 0]
        if len(p) and len(q):
            tot += ((p[:, None] > q[None, :]) + 0.5 * (p[:, None] == q[None, :])).sum()
            cnt += len(p) * len(q)
    return float(tot / cnt) if cnt else None


_RANDOM_CACHE = {}


def random_baseline_fast(X, y, n_dir=200, seed=2026):
    """Same as probe_core.random_baseline (same random directions), vectorised."""
    key = (n_dir, seed, X.shape[1])
    if key not in _RANDOM_CACHE:
        _RANDOM_CACHE[key] = np.random.default_rng(seed).standard_normal((n_dir, X.shape[1]))
    S = X @ _RANDOM_CACHE[key].T
    y = np.asarray(y).astype(int)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    r = rankdata(S, axis=0)
    a = (r[y == 1].sum(0) - npos * (npos + 1) / 2.0) / (npos * nneg)
    a = np.maximum(a, 1 - a)
    return float(np.mean(a)), float(np.percentile(a, 95))


def shuffle_baseline_contrast(c, X, n_perm=100, k=5, seed=0):
    """Held-out AUROC with labels permuted within the contrast's own rows.

    Same semantics and random draws as probe_core.shuffle_baseline (for diff-means contrasts
    it returns identical numbers). For d_support the joint (solvable, key) label of each row
    is permuted, the full DiD pipeline is rerun, and each evaluation set is read off the
    permuted labels. Returns {eval: (mean, 95th percentile)}.
    """
    rng = np.random.default_rng(seed)
    res = {e: [] for e in c.evals}
    for p in range(n_perm):
        perm = rng.permutation(len(c.rows))
        lab = sub_labels(c.labels, perm)
        folds = make_folds(c.groups, k, seed + p)
        s, _ = cv_scores(c, X, folds, lab)
        for e in c.evals:
            m, y = c.eval_mask(e, lab)
            res[e].append(auroc_fast(s[m], y))
    return {e: (float(np.mean(v)), float(np.percentile(v, 95))) for e, v in res.items()}


def _tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    # keep one-character tokens: digits of the answer in the K+ note matter
    return TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                           sublinear_tf=True)


def text_cv_auroc(texts, y, groups, folds):
    """TF-IDF + logistic regression on the rendered prompt, held-out AUROC on the given folds.

    The vocabulary is fit on the training folds only.
    """
    from sklearn.linear_model import LogisticRegression
    texts, y = np.asarray(texts), np.asarray(y).astype(int)
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        vec = _tfidf()
        A = vec.fit_transform(texts[tr])
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(A, y[tr])
        s[te] = clf.decision_function(vec.transform(texts[te]))
    return auroc_fast(s, y)


def text_did_scores(texts, labels, folds):
    """Text analogue of d_support: the DiD of mean TF-IDF vectors, fit on training folds.

    The note words cancel exactly as in the hidden-state DiD, so this is the text baseline
    matched to d_support (the plain classifier on Uk+/Uk- reads the note and sits near 1.0).
    """
    texts = np.asarray(texts)
    s = np.full(len(texts), np.nan)
    for tr, te in folds:
        vec = _tfidf()
        A = vec.fit_transform(texts[tr])
        sv, k = labels["solvable"][tr].astype(bool), labels["key"][tr].astype(bool)

        def mean(mask):
            return np.asarray(A[mask].mean(0)).ravel()
        d = (mean(~sv & k) - mean(~sv & ~k)) - (mean(sv & k) - mean(sv & ~k))
        s[te] = vec.transform(texts[te]) @ d
    return s


# ----------------------------------------------------------------------------------------
# Small numerics
# ----------------------------------------------------------------------------------------

def safe_cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(a @ b / (na * nb))


def half_split(ids, strata=None, seed=0):
    """Split the problem ids into two disjoint halves (A, B), stratified by `strata` if given."""
    ids = np.asarray(ids)
    strata = np.zeros(len(ids), int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    A, B = [], []
    for s in np.unique(strata):
        u = np.unique(ids[strata == s])
        p = rng.permutation(len(u))
        A.append(u[p[: len(u) // 2]])
        B.append(u[p[len(u) // 2:]])
    return np.concatenate(A), np.concatenate(B)


def fit_on_items(c, X, items):
    """Contrast c fit on the rows of the given problems only. X holds the contrast's rows."""
    idx = np.where(np.isin(c.groups, items))[0]
    return c.fit(X[idx], sub_labels(c.labels, idx))


def split_half_cos(a, b):
    """Cosine between two directions without shared estimation noise.

    a, b: (direction fit on half A, direction fit on half B) for each of the two directions.
    A cosine of two directions fit on the same rows is biased by their shared noise (in d=4096
    with ~120 problems this is large: d_support contains -(W K+ - W K-), the raw form of
    d_key_high, so their same-data cosine is pushed negative even when the signals are
    orthogonal). Here each direction is fit on a different half of the problems, and the cross
    cosine is divided by sqrt(reliability_a * reliability_b), the split-half cosine of each
    direction with itself (Spearman's correction for attenuation). The corrected value can
    exceed 1 in magnitude when the reliabilities are low; it is None if a reliability is <= 0.
    """
    cross = 0.5 * (safe_cos(a[0], b[1]) + safe_cos(a[1], b[0]))
    ra, rb = safe_cos(a[0], a[1]), safe_cos(b[0], b[1])
    dis = cross / np.sqrt(ra * rb) if (ra > 0 and rb > 0) else float("nan")
    return {"split": cross, "rel_a": ra, "rel_b": rb, "disattenuated": float(dis)}


def half_bootstrap_weights(uniq, A, n_boot, seed):
    """B x len(uniq) weights for half A and for half B, each half resampled within itself."""
    rng = np.random.default_rng(seed)
    inA = np.isin(uniq, A)
    ia, ib = np.where(inA)[0], np.where(~inA)[0]
    WA, WB = np.zeros((n_boot, len(uniq))), np.zeros((n_boot, len(uniq)))
    for b in range(n_boot):
        WA[b] = np.bincount(rng.choice(ia, len(ia)), minlength=len(uniq))
        WB[b] = np.bincount(rng.choice(ib, len(ib)), minlength=len(uniq))
    return WA, WB


def boot_split_half_ci(xA, xB, yA, yB):
    """95% interval of the disattenuated split-half cosine over bootstrap samples (B x d stacks)."""
    cross = 0.5 * (np.sum(xA * yB, 1) + np.sum(xB * yA, 1))
    rx, ry = np.sum(xA * xB, 1), np.sum(yA * yB, 1)
    ok = (rx > 0) & (ry > 0) & np.isfinite(cross)
    if ok.sum() < 10:
        return (None, None)
    v = cross[ok] / np.sqrt(rx[ok] * ry[ok])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def safe_spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def project_out(X, u):
    """Remove the component along u from every row."""
    n = np.linalg.norm(u)
    if n == 0:
        return X
    u = u / n
    return X - np.outer(X @ u, u)


def boot_directions(c, X, Wt):
    """Unit directions refit on B weighted resamples. Wt is B x n_rows (problem counts)."""
    def wmean(mask):
        w = Wt[:, mask]
        return (w @ X[mask]) / w.sum(1, keepdims=True)
    if c.kind == "diff_means":
        y = c.labels["y"] == 1
        D = wmean(y) - wmean(~y)
    else:
        s, k = c.labels["solvable"] == 1, c.labels["key"] == 1
        D = (wmean(~s & k) - wmean(~s & ~k)) - (wmean(s & k) - wmean(s & ~k))
    n = np.linalg.norm(D, axis=1, keepdims=True)
    return D / np.where(n > 0, n, 1.0)


# ----------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------

def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
    print("wrote %s" % path)


def f3(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "  -  "
    return "%.3f" % x


def ci_str(ci):
    if ci is None or ci[0] is None:
        return "      -       "
    return "[%.3f, %.3f]" % tuple(ci)


def check(checks, name, ok, value, rule):
    """Record and print one acceptance check. A FAIL never stops the script."""
    ok = bool(ok) if ok is not None else False
    checks[name] = {"pass": ok, "value": value, "rule": rule}
    print("%s  %-34s %-10s %s" % ("PASS" if ok else "FAIL", name,
                                  f3(value) if isinstance(value, float) else str(value), rule))


# Colour per direction: categorical slots 1-5 of the reference palette, fixed order.
COLORS = {"d_WR": "#2a78d6", "d_solve": "#eb6834", "d_key_low": "#1baf7a",
          "d_key_high": "#eda100", "d_support": "#e87ba4", "d_refusal": "#008300"}
MARKERS = {"d_WR": "o", "d_solve": "s", "d_key_low": "^", "d_key_high": "v", "d_support": "D"}
PROMPT_COLORS = {"P0": "#2a78d6", "P1": "#eb6834", "P2": "#1baf7a"}
