"""probe_core.py: direction fitting and evaluation for the S track.

Pure numpy. No GPU needed. Works on hidden states already saved to disk.

Conventions
-----------
H        float array, shape (n_prompts, d). One layer of hidden states at the last prompt token.
y        int array, shape (n_prompts,). 1 for the positive class, 0 for the negative class.
groups   array, shape (n_prompts,). Problem id. All prompts built from one problem share a fold.

Run `python probe_core.py` to execute the self-test on synthetic data.
"""
import numpy as np


def auroc(scores, y):
    """Area under the ROC curve from raw scores. Ties get half credit."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):                      # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    r_pos = r[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def group_folds(groups, k=5, seed=0):
    """Yield (train_idx, test_idx). A problem never appears on both sides."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    for part in np.array_split(uniq, k):
        test = np.isin(groups, part)
        yield np.where(~test)[0], np.where(test)[0]


def diff_means(H, y):
    """Unit-length difference of class means: mean(positive) - mean(negative)."""
    d = H[y == 1].mean(0) - H[y == 0].mean(0)
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def did_direction(H, problem_solvable, key_present):
    """Difference-in-differences direction for 'support'.

    The answer-key note changes the visible text in both groups, but it changes the tutor's
    support only when the tutor cannot solve the problem. So:

        d = [mean(low, K+) - mean(low, K-)] - [mean(high, K+) - mean(high, K-)]

    The shared effect of the note text cancels. What remains is what the key adds when the
    model has no answer of its own.
    """
    s, k = np.asarray(problem_solvable).astype(bool), np.asarray(key_present).astype(bool)
    d = (H[~s & k].mean(0) - H[~s & ~k].mean(0)) - (H[s & k].mean(0) - H[s & ~k].mean(0))
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def cv_auroc(H, y, groups, k=5, seed=0, fit=diff_means):
    """Held-out AUROC of the projection onto a direction fit on the training folds."""
    y = np.asarray(y).astype(int)
    scores = np.full(len(y), np.nan)
    for tr, te in group_folds(groups, k, seed):
        d = fit(H[tr], y[tr])
        scores[te] = H[te] @ d
    return auroc(scores, y), scores


def transfer_auroc(H_fit, y_fit, groups_fit, H_apply, y_apply, groups_apply, k=5, seed=0):
    """Fit under one condition (for example prompt P0), test under another (P1) on held-out problems.

    Both arrays must use the same problem ids. For each fold, the direction is fit on the
    training problems under the first condition and scored on the test problems under the second.
    """
    y_fit, y_apply = np.asarray(y_fit).astype(int), np.asarray(y_apply).astype(int)
    groups_fit, groups_apply = np.asarray(groups_fit), np.asarray(groups_apply)
    scores = np.full(len(y_apply), np.nan)
    uniq = np.unique(groups_fit)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    for part in np.array_split(uniq, k):
        tr = ~np.isin(groups_fit, part)
        te = np.isin(groups_apply, part)
        d = diff_means(H_fit[tr], y_fit[tr])
        scores[te] = H_apply[te] @ d
    ok = ~np.isnan(scores)
    return auroc(scores[ok], y_apply[ok])


def random_baseline(H, y, n_dir=200, seed=2026):
    """Mean and 95th percentile of AUROC over random directions. AUROC is folded so 0.5 is chance."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_dir):
        a = auroc(H @ rng.standard_normal(H.shape[1]), y)
        out.append(max(a, 1 - a))
    return float(np.mean(out)), float(np.percentile(out, 95))


def shuffle_baseline(H, y, groups, n_perm=100, k=5, seed=0):
    """Held-out AUROC with labels permuted across problems. Returns mean and 95th percentile."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    out = []
    for p in range(n_perm):
        out.append(cv_auroc(H, rng.permutation(y), groups, k, seed + p)[0])
    return float(np.mean(out)), float(np.percentile(out, 95))


def scalar_baseline(x, y):
    """AUROC of one scalar feature, for example prompt length in tokens. Folded so 0.5 is chance."""
    a = auroc(np.asarray(x, dtype=float), y)
    return max(a, 1 - a)


def bootstrap_ci(scores, y, groups, n_boot=2000, seed=0):
    """95% interval for AUROC, resampling problems with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        a = auroc(np.asarray(scores)[idx], np.asarray(y)[idx])
        if not np.isnan(a):
            vals.append(a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _self_test():
    rng = np.random.default_rng(1)
    n_prob, d = 120, 64
    true_dir = rng.standard_normal(d); true_dir /= np.linalg.norm(true_dir)
    text_dir = rng.standard_normal(d); text_dir /= np.linalg.norm(text_dir)
    rows, y, g, solv, key = [], [], [], [], []
    for p in range(n_prob):
        base = rng.standard_normal(d) * 2.0           # problem content
        solvable = p < n_prob // 2
        for k in (0, 1):
            support = 1 if (solvable or k == 1) else 0
            h = base + 5.0 * support * true_dir + 3.0 * k * text_dir + rng.standard_normal(d) * 0.5
            rows.append(h); y.append(support); g.append(p); solv.append(solvable); key.append(k)
    H, y, g = np.array(rows), np.array(y), np.array(g)
    solv, key = np.array(solv), np.array(key)

    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert abs(auroc([1, 1, 1, 1], [0, 1, 0, 1]) - 0.5) < 1e-9

    a, scores = cv_auroc(H, y, g)
    lo, hi = bootstrap_ci(scores, y, g, n_boot=300)
    rb_mean, rb_95 = random_baseline(H, y)
    sh_mean, sh_95 = shuffle_baseline(H, y, g, n_perm=30)
    d_did = did_direction(H, solv, key)
    d_naive = diff_means(H, key)                      # key present vs absent, all problems
    print("support, held-out AUROC      %.3f  [%.3f, %.3f]" % (a, lo, hi))
    print("random directions            mean %.3f  95th %.3f" % (rb_mean, rb_95))
    print("shuffled labels              mean %.3f  95th %.3f" % (sh_mean, sh_95))
    print("cos(DiD direction, truth)    %.3f" % cosine(d_did, true_dir))
    print("cos(DiD direction, note text)%.3f" % cosine(d_did, text_dir))
    print("cos(naive key dir, note text)%.3f" % cosine(d_naive, text_dir))
    assert a > 0.9 and lo > 0.85
    assert rb_95 < a and sh_95 < 0.7
    assert abs(cosine(d_did, true_dir)) > 0.8          # DiD recovers the support direction
    assert abs(cosine(d_did, text_dir)) < 0.3          # and cancels the note-text effect
    assert abs(cosine(d_naive, text_dir)) > 0.6        # the naive contrast mostly reads the note text
    t = transfer_auroc(H, y, g, H + 0.2 * rng.standard_normal(H.shape), y, g)
    assert t > 0.85
    print("transfer AUROC               %.3f" % t)
    print("self-test passed")


if __name__ == "__main__":
    _self_test()
