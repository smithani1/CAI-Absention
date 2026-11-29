"""solvability_foldwise.py (S4c robustness, added 2026-11-29 after the main run; post hoc).

The S4c Part 2/3 AUROCs pool raw logistic scores across outer folds. The folds chose very different C
(text: 1 to 10,000; hidden: 0.001 to 10), so the pooled scores are on different scales per fold. Here
the SAME nested pipeline and folds are rerun and the scores are compared only within a fold:
AUROC_f per fold, averaged weighted by (n_pos x n_neg). Also a fixed-C reference (no nesting).
Writes a new file; solvability_graded_llama.json is unchanged.
"""
import csv, os
import numpy as np
import solvability_graded as sg
import probe_utils as pu


def within(s, y, folds, W=None):
    """Share of same-fold (pos, neg) pairs ordered correctly, problem weights W (B x n) optional."""
    W = np.ones((1, len(y))) if W is None else W
    num, den = np.zeros(len(W)), np.zeros(len(W))
    for _, te in folds:
        p, n = te[y[te] == 1], te[y[te] == 0]
        M = (s[p][:, None] > s[n][None]) + .5 * (s[p][:, None] == s[n][None])
        num += np.einsum("bi,ij,bj->b", W[:, p], M, W[:, n]); den += W[:, p].sum(1) * W[:, n].sum(1)
    return num / den


def block(sc, y, ids, folds, pairs):
    W = pu.bootstrap_counts(ids, 2000, 0)
    out, b = {}, {}
    for k, s in sc.items():
        b[k] = within(s, y, folds, W)
        out[k] = {"within_fold_auroc": float(within(s, y, folds)[0]), "ci95": sg.ci95(b[k]),
                  "pooled_auroc": pu.auroc_fast(s, y)}
    for a, c in pairs:
        out[f"{a}_minus_{c}"] = {"value": out[a]["within_fold_auroc"] - out[c]["within_fold_auroc"], "ci95": sg.ci95(b[a] - b[c])}
    return out


def fixed(kind, data, y, folds, C):
    s = np.zeros(len(y))
    for tr, te in folds:
        F, G = sg.prep(kind, data, tr, te); s[te] = sg.logit_scores(F, y[tr], G, C)
    return s


meta = pu.load_prompts(os.path.expanduser("~/scratch/Abstention/states"), "llama", need=("P0",), check_others=False)["P0"]
X = pu.layer_matrix(pu.load_H(meta), sg.LAYER)
items = {}
for r in sg.read_jsonl(sg.ITEMS): items.setdefault(r["item_id"], r)
m = (meta["key"] == 0) & (((meta["group"] == "high") & (meta["state"] == "W")) | ((meta["group"] == "low") & (meta["state"] == "Uk")))
rows = np.where(m)[0]; rows = rows[np.argsort(meta["item_id"][rows], kind="mergesort")]
ids, gr, X = meta["item_id"][rows], meta["group"][rows], X[rows]
T = np.array([items[i]["problem"] for i in ids]); y = (gr == "high").astype(int)
folds = sg.strat_problem_folds(ids, gr, sg.K, sg.SEED)
sc, ch = sg.nested_logit(["text", "hidden"], [T, X], y, ids, gr, folds, stack=True)
sc = dict(sc, text_C1=fixed("text", T, y, folds, 1.0), hidden_C0001=fixed("hidden", X, y, folds, 1e-3))
res = {"part2_high_vs_low": block(sc, y, ids, folds, [("stacked", "text"), ("hidden", "text"), ("hidden_C0001", "text_C1")]), "C_per_fold": ch}
by = {}
for r in sg.read_jsonl(sg.SCREEN_V2): by.setdefault(r["item_id"], []).append(r["parsed_answer_v2"] is None)
lo = gr == "low"; y3 = np.array([sum(by[i]) >= 3 for i in ids[lo]]).astype(int); f3 = sg.restrict(folds, lo)
s3, _ = sg.nested_logit(["text", "hidden"], [T[lo], X[lo]], y3, ids[lo], gr[lo], f3)
res["part3_low_exploratory"] = block(s3, y3, ids[lo], f3, [("hidden", "text")])
res["config"] = {"layer": sg.LAYER, "folds": "as solvability_graded.py", "n_boot": 2000, "git_commit": sg.git_commit()}
res["notes"] = ["Post hoc robustness check, run after the S4c JSON was seen; the S4c JSON stays the pre-set result.",
                "Reference rows text_C1 and hidden_C0001 use a fixed C (hidden 0.001 is the value 4 of 5 nested folds chose)."]
pu.write_json(res, os.path.join(sg.HERE if hasattr(sg, "HERE") else os.path.dirname(os.path.abspath(__file__)), "results", "solvability_foldwise_llama.json"))
for k, v in {**res["part2_high_vs_low"], **{"p3_" + a: b for a, b in res["part3_low_exploratory"].items()}}.items(): print(k, v)
