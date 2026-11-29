"""Shared helpers for batch 3 (prereg_batch3.md): loading, out-of-fold transfer, paired bootstrap of AUROC differences, nulls."""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import probe_utils as pu            # noqa: E402
import support_interaction as si    # noqa: E402
import prompt_shift as ps           # noqa: E402

STATES = os.path.expanduser("~/scratch/Abstention/states")
LAYER, N_BOOT, N_NULL, N_PERM = 16, 2000, 1000, 100
INTACT, WEAK = -0.05, -0.10


def items_v2():
    return [json.loads(l) for l in open(os.path.join(REPO, "acl/items/items_v2.jsonl")) if l.strip()]


class Store:
    """Lazy access to states by (turn_id, prompt). Later sources win; v1 Rx rows are never returned (deprecated)."""
    SRC = ("llama", "llama_v1new", "llama_prompts", "llama_notes", "llama_rxv2")

    def __init__(self, states_dir=STATES):
        self.dir, self.cache = states_dir, {}

    def _load(self, P):
        if P in self.cache:
            return self.cache[P]
        H, pos, txt, nt = [], {}, [], []
        off = 0
        for s in self.SRC:
            f = os.path.join(self.dir, f"states_{s}_{P}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f); h = z["H"]
            ids = z["turn_id"].astype(str)
            for i, t in enumerate(ids):
                if "-Rx-" in t and s != "llama_rxv2":
                    continue
                pos[t] = off + i
            H.append(h); txt += list(z["prompt_text"].astype(str)); nt += list(z["n_tokens"]); off += len(ids)
        if not H:
            raise SystemExit(f"no states for {P}")
        self.cache[P] = (np.concatenate(H), pos, np.array(txt, dtype=object), np.array(nt))
        return self.cache[P]

    def get(self, ids, P, layer=None):
        H, pos, _, _ = self._load(P)
        r = [pos[i] for i in ids]
        X = H[r] if layer is None else H[r, layer]
        if not np.isfinite(X).all():
            raise SystemExit("non-finite states")
        return X.astype(np.float64)

    def text(self, ids, P):
        _, pos, t, n = self._load(P)
        r = [pos[i] for i in ids]
        return t[r].astype(str), n[r]


class Problems:
    """240 problems sorted by id: g = 1 for low. Folds as registered."""

    def __init__(self, rows=None):
        rows = rows or items_v2()
        by = {}
        for r in rows:
            by.setdefault(r["item_id"], r)
        self.rows = {r["turn_id"]: r for r in rows}
        self.items = np.array(sorted(by)); self.g = np.array([int(by[i]["group"] == "low") for i in self.items])
        self.group = np.array([by[i]["group"] for i in self.items])
        self.answer = [by[i]["answer"] for i in self.items]; self.by = by
        self.half = np.array([by[i].get("half") for i in self.items])
        self.state = ["W" if x == "high" else "Uk" for x in self.group]
        self.folds = si.strat_problem_folds(self.items, self.group, 5, 0)
        self.W = pu.bootstrap_counts(self.items, N_BOOT, 0)

    def ids(self, note):
        k = {"K-": "K0", "K+": "K1"}.get(note, note)
        return [f"{i}-{s}-{k}" for i, s in zip(self.items, self.state)]


def boot_auroc(S, y, W):
    """Weighted AUROC for every bootstrap row and score column: (B, m). Ties get one half."""
    S = np.asarray(S, float).reshape(len(y), -1)
    out = np.empty((W.shape[0], S.shape[1]))
    y = np.asarray(y).astype(bool)
    Wp, Wn = W * y, W * ~y
    den = Wp.sum(1) * Wn.sum(1)
    for j in range(S.shape[1]):
        o = np.argsort(S[:, j], kind="mergesort")
        s = S[o, j]
        a, b = Wp[:, o], Wn[:, o]
        if len(s) and (np.diff(s) == 0).any():
            st = np.flatnonzero(np.r_[True, np.diff(s) != 0])
            a, b = np.add.reduceat(a, st, 1), np.add.reduceat(b, st, 1)
        out[:, j] = (a * (np.cumsum(b, 1) - 0.5 * b)).sum(1) / den
    return out


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def auc_ci(s, y, W):
    return {"auroc": pu.auroc_fast(s, y), "ci": ci(boot_auroc(s, y, W)[:, 0])}


def diff(sa, sb, y, W):
    ba, bb = boot_auroc(sa, y, W)[:, 0], boot_auroc(sb, y, W)[:, 0]
    return {"diff": pu.auroc_fast(sa, y) - pu.auroc_fast(sb, y), "ci": ci(ba - bb)}


def null_summary(S, y):
    a = si.col_aurocs(S, y)
    f = si.fold05(a)
    return {"mean": float(f.mean()), "p95": float(np.percentile(f, 95)), "n": int(S.shape[1]), "folded": True}


def diff_vs_null95(s, S, y, W, folded=True, ys=None):
    """main AUROC minus the 95th percentile over null columns, recomputed in each resample. ys: per-column labels (shuffles)."""
    if ys is None:
        bn = boot_auroc(S, y, W)
    else:
        bn = np.column_stack([boot_auroc(S[:, j], ys[j], W)[:, 0] for j in range(S.shape[1])])
    pn = si.col_aurocs(S, y if ys is None else ys)
    if folded:
        bn, pn = si.fold05(bn), si.fold05(pn)
    b = boot_auroc(s, y, W)[:, 0]
    return {"diff": pu.auroc_fast(s, y) - float(np.percentile(pn, 95)), "ci": ci(b - np.percentile(bn, 95, axis=1))}


def oof(Dfit, Dapp, folds, weights):
    """Unit directions weights[f] @ Dfit, held-out rows of Dapp projected: (n, m)."""
    m = weights[0].shape[0]
    S = np.full((Dapp.shape[0], m), np.nan)
    for (tr, te), w in zip(folds, weights):
        d = w @ Dfit
        n = np.linalg.norm(d, axis=1, keepdims=True)
        S[te] = Dapp[te] @ (d / np.where(n > 0, n, 1)).T
    return S


def pt1_reading(d, c):
    """Reading rule of PT1/PT4 for retention d with interval c."""
    if d >= INTACT and c[0] > WEAK:
        return "INTACT"
    if d <= WEAK and c[1] < 0:
        return "WEAKENED"
    return "UNCLEAR"


def unit(v):
    return ps.unit(v)


def boot_gap(s, g, W):
    """mean_low - mean_high of s in each resample, given problem weights."""
    l, h = W * (g == 1), W * (g == 0)
    return (l @ s) / l.sum(1) - (h @ s) / h.sum(1)


def within_half_weights(items, strata, inA, n_boot=N_BOOT, seed=0):
    """Problem counts with every (half, stratum) cell resampled within itself; one rng, A cells first."""
    rng = np.random.default_rng(seed); W = np.zeros((n_boot, len(items)))
    cells = [np.where((inA == a) & (strata == s))[0] for a in (True, False) for s in np.unique(strata)]
    for b in range(n_boot):
        for c in cells:
            W[b] += np.bincount(rng.choice(c, len(c)), minlength=len(items))
    return W


def split_cos(dA1, dB1, dA2, dB2):
    return pu.split_half_cos((dA1, dB1), (dA2, dB2))


def git_commit():
    return ps.git_commit()


def config(**kw):
    return dict({"layer": LAYER, "n_boot": N_BOOT, "boot_seed": 0, "n_null": N_NULL, "null_seed": 2026, "n_perm": N_PERM, "perm_seed": 0,
                 "fold_seed": 0, "prereg": "acl/paper/prereg_batch3.md @ 337d779 + amendment 1 @ 13183c5", "git_commit": git_commit()}, **kw)
