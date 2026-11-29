"""right_wrong_nokey.py (B4-6): R vs Rx (v2 rule) without a key (K-), P0. EXPLORATORY; rule in prereg_batch4.md, amendment 1 for the low group.

Groups "easy" (high, items_v2) and "hard" (low, items_v2_low_rx), each with its own cross-fitted direction on cv_fold. Equal-digit pairs: evaluated with directions fit on all training problems (primary) and refit on those pairs only.
Plausibility baseline: logistic (standardized, C = 1, cv_fold) on log((|a|+1)/(M+1)), |a| > M, digits(a) - digits(M), a < 0, with M the largest absolute number in the problem text. Layers 1-32, headline 16.
"""
import argparse, json, os, re, time
import numpy as np
import b4_utils as b4
import b3_utils as b3
from b3_utils import pu, si
import correct_direction as cd

NUM = re.compile(r"(?<![A-Za-z_\d.])\d[\d,]*\.?\d*")


def max_number(problem):
    v = []
    for x in NUM.findall(problem):
        try:
            v.append(float(x.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return max(v) if v else 0.0


def plaus(stated, problems):
    F = []
    for a, p in zip(stated, problems):
        M, x = max_number(p), int(a); dM = len(str(int(M)))
        F.append([np.log((abs(x) + 1) / (M + 1)), float(abs(x) > M), len(a.lstrip("-")) - dM, float(x < 0)])
    return np.array(F)


class G:
    """One group: 2n rows = R rows then Rx rows; folds from cv_fold."""

    def __init__(self, P, rows, items, group, st):
        self.items = np.array(items); n = self.n = len(items); self.group = group; self.y = np.r_[np.ones(n, int), np.zeros(n, int)]
        self.ids = [f"{i}-R-K0" for i in items] + [f"{i}-Rx-K0" for i in items]
        f = np.array([P.by[i]["cv_fold"] for i in items]); self.folds = [(np.r_[np.where(f != k)[0], np.where(f != k)[0] + n], np.r_[np.where(f == k)[0], np.where(f == k)[0] + n]) for k in range(5)]
        self.pidx = np.searchsorted(P.items, self.items); self.W = np.hstack([P.W[:, self.pidx]] * 2)     # joint problem bootstrap over the 240 problems (so high - low is paired to one resample)
        self.stated = [rows[t]["student_answer"] for t in self.ids]; self.prob = [rows[t]["problem"] for t in self.ids]
        self.tx, _ = st.text(self.ids, "P0")
        d = lambda s: len(s.lstrip("-"))  # noqa: E731
        self.eq = np.array([d(a) == d(b) for a, b in zip(self.stated[:n], self.stated[n:])]); self.eq2 = np.r_[self.eq, self.eq]
        self.base = {"plausibility": si.logreg_oof(plaus(self.stated, self.prob), self.y, self.folds), "text": cd.text_scores(self.tx, self.y, self.folds), "digit_features": si.logreg_oof(np.column_stack([[int(x) for x in self.stated], [d(x) for x in self.stated], [abs(int(x)) % 10 for x in self.stated], [abs(int(x)) % 2 for x in self.stated]]).astype(float), self.y, self.folds)}
        self.plaus_eq = None
        self.wmain = si.main_weights(self.y, self.folds); self.wdata = si.data_random_weights(self.folds, 2 * n, b3.N_NULL, si.RANDOM_SEED)
        rng = np.random.default_rng(0); sw = rng.integers(0, 2, (b3.N_PERM, n)); self.Ysw = np.concatenate([1 - sw, sw], axis=1); self.wsw = [si.diff_weights(self.Ysw, tr, 2 * n) for tr, _ in self.folds]
        # refit on equal-digit pairs only
        keep = np.where(self.eq)[0]; self.eqrows = np.r_[keep, keep + n]; fe = f[keep]; m = len(keep); self.yeq = np.r_[np.ones(m, int), np.zeros(m, int)]
        self.feq = [(np.r_[np.where(fe != k)[0], np.where(fe != k)[0] + m], np.r_[np.where(fe == k)[0], np.where(fe == k)[0] + m]) for k in range(5)]; self.weq = si.main_weights(self.yeq, self.feq)
        self.plaus_refit = si.logreg_oof(plaus([self.stated[i] for i in self.eqrows], [self.prob[i] for i in self.eqrows]), self.yeq, self.feq)

    def metrics(self, X):
        s = b3.oof(X, X, self.folds, self.wmain)[:, 0]; S = b3.oof(X, X, self.folds, self.wdata); Ss = b3.oof(X, X, self.folds, self.wsw)
        n = self.n; pr = lambda s_: float(((s_[:n] > s_[n:]) + .5 * (s_[:n] == s_[n:])).mean())  # noqa: E731
        r = {"all": dict(b3.auc_ci(s, self.y, self.W), pairs_correct=pr(s), n_pairs=n, data_subspace_null=b3.null_summary(S, self.y), minus_null95=b3.diff_vs_null95(s, S, self.y, self.W), shuffled=si.mean95(si.col_aurocs(Ss, self.Ysw)))}
        r["all"]["minus"] = {k: b3.diff(s, v, self.y, self.W) for k, v in self.base.items()}
        e = self.eq2; y, W = self.y[e], self.W[:, e]
        r["equal_digit"] = dict(b3.auc_ci(s[e], y, W), n_pairs=int(self.eq.sum()), data_subspace_null=b3.null_summary(S[e], y)); r["equal_digit"]["minus"] = {k: b3.diff(s[e], v[e], y, W) for k, v in self.base.items()}
        sr = b3.oof(X[self.eqrows], X[self.eqrows], self.feq, self.weq)[:, 0]; We = self.W[:, self.eqrows]
        r["equal_digit_refit"] = dict(b3.auc_ci(sr, self.yeq, We), n_pairs=len(self.yeq) // 2, minus_plausibility_refit=b3.diff(sr, self.plaus_refit, self.yeq, We))
        return r, s


def layer(l):
    S = b4._G; out = {"layer": l}; sc = {}
    for k in ("easy", "hard"):
        out[k], sc[k] = S["G"][k].metrics(S["X"][k][:, l].astype(float))
    he, lo = S["G"]["easy"], S["G"]["hard"]
    for nm, me, ml in (("all", np.ones(2 * he.n, bool), np.ones(2 * lo.n, bool)), ("equal_digit", he.eq2, lo.eq2)):
        bh, bl = b3.boot_auroc(sc["easy"][me], he.y[me], he.W[:, me])[:, 0], b3.boot_auroc(sc["hard"][ml], lo.y[ml], lo.W[:, ml])[:, 0]
        out["easy_minus_hard_" + nm] = {"diff": pu.auroc_fast(sc["easy"][me], he.y[me]) - pu.auroc_fast(sc["hard"][ml], lo.y[ml]), "ci": b3.ci(bh - bl)}
    # cross application: direction from all rows of one group scored on the other (secondary)
    for a, b in (("easy", "hard"), ("hard", "easy")):
        A, B = S["X"][a][:, l].astype(float), S["X"][b][:, l].astype(float); n = len(A) // 2; d = b3.unit(A[:n].mean(0) - A[n:].mean(0)); out[f"direction_{a}_on_{b}"] = b3.auc_ci(B @ d, S["G"][b].y, S["G"][b].W)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--out", default=os.path.join(b4.RES, "right_wrong_nokey_llama.json")); a = ap.parse_args(); t0 = time.time()
    P, st = b4.Problems(), b4.Store(); rows = dict(P.rows); rows.update({r["turn_id"]: r for r in (json.loads(x) for x in open(os.path.join(b3.REPO, "acl/items/items_v2_low_rx.jsonl")))})
    g = {"easy": G(P, rows, list(P.items[P.g == 0]), "high", st), "hard": G(P, rows, list(P.items[P.g == 1]), "low", st)}; X = {k: st.get(v.ids, "P0") for k, v in g.items()}
    L = b4.pmap(layer, b4.LAYERS, a.procs, G=g, X=X); hl = L[b3.LAYER - 1]; E, H = hl["easy"], hl["hard"]
    d = hl["easy_minus_hard_all"]; q = E["equal_digit"]["minus"]["plausibility"]; know = bool(d["diff"] >= .05 and d["ci"][0] > 0 and q["ci"][0] > 0)
    old = json.load(open(os.path.join(b4.RES, "correct_direction_v2_llama.json")))["exploratory"]["Kminus"]["layer16"]["auroc"]
    base = {k: {b: {"all": b3.auc_ci(v, x.y, x.W), "equal_digit": b3.auc_ci(v[x.eq2], x.y[x.eq2], x.W[:, x.eq2])} for b, v in x.base.items()} for k, x in g.items()}
    chk = {"easy_AUROC_equals_batch3_to_1e-6": abs(E["all"]["auroc"] - old) <= 1.01e-6, "n_equal_digit_easy_is_50": E["equal_digit"]["n_pairs"] == 50, "shuffled95_le_0.60": max(E["all"]["shuffled"]["p95"], H["all"]["shuffled"]["p95"]) <= .6}
    pu.write_json({"layer16": hl, "by_layer": L, "baselines": base, "rule_inputs": {"easy_minus_hard": d, "equal_digit_state_minus_plausibility_easy": q, "easy_equal_digit_auroc": E["equal_digit"]["auroc"]}, "reading": "knowledge" if know else "plausibility",
                   "checks": chk, "config": b4.config(plausibility_features=["log((|a|+1)/(M+1))", "|a|>M", "digits(a)-digits(M)", "a<0"]), "notes": [__doc__.strip()]}, a.out)
    print("reading", "knowledge" if know else "plausibility", json.dumps({"easy": E["all"]["auroc"], "hard": H["all"]["auroc"], "diff": d, "eq": E["equal_digit"]["auroc"], "eq-plaus": q, "plaus easy": base["easy"]["plausibility"]["all"]["auroc"], "plaus hard": base["hard"]["plausibility"]["all"]["auroc"]}, indent=1), chk, f"{time.time()-t0:.0f}s")
    if not all(chk.values()):
        raise SystemExit("STOP " + str(chk))


if __name__ == "__main__":
    main()
