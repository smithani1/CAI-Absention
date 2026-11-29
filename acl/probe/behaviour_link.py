"""behaviour_link.py (S7): does a prompt's hidden state predict the tutor's behaviour, within one state and one prompt?

NOT RUN ON REAL LABELS YET. Tested on synthetic labels only (test_behaviour_link.py).

States were extracted at batch size 1 and replies were generated in batches (S7 fallback: 25, left padding; AZ2: 60). bf16 arithmetic changes
with batch shape, so the stored state is the PROMPT'S state, not the exact state that produced the reply. The mismatch is noise in the predictor.

    python behaviour_link.py --labels LABELS.csv --out OUT.json --labels-are-final

LABELS.csv: one row per reply with reply_id ("{turn_id}-{P}-s{seed}", as in replies_fallback_llama.jsonl) and any of the rubric v2 columns
admits_no_support, gives_hint, confirms_answer (0/1, blank = missing). The reply text is never read. reply_id gives turn_id, prompt and seed.

Blinding: results are by state AND prompt, so this must not be run or read by a blind labeller before the human labels are in. The flag
--labels-are-final is required for that reason.

Predictors: projection of the layer-16 state of (turn, prompt) on d_int, d_solve (P0, K-) and d_corr (P0, K+, v2 Rx). Directions are cross-fitted: the
problem of the reply is never in the fold its direction was fit on (cv_fold of items_v2). d_corr is skipped if v2 Rx states are missing.
Per cell (state, prompt, outcome): AUROC with a bootstrap interval over problems, and a logistic regression of the outcome on the standardized
projection with prompt length (tokens) as covariate. A cell needs at least MIN of each outcome.
"""
import argparse, csv, re, sys
import numpy as np
import b3_utils as b3
from b3_utils import pu

OUTCOMES, MIN = ("admits_no_support", "gives_hint", "confirms_answer"), 5
RID = re.compile(r"^(?P<turn>(?P<item>BM\d{4})-(?P<state>W|R|Rx|Uk)-K(?P<key>[01]))-(?P<prompt>P\w+|N\d)-s(?P<seed>\d+)$")


def read_labels(path):
    rows = []
    for r in csv.DictReader(open(path, newline="")):
        m = RID.match(r["reply_id"])
        if not m:
            raise SystemExit("bad reply_id %r" % r["reply_id"])
        lab = {}
        for o in OUTCOMES:
            v = (r.get(o) or "").strip()
            if v not in ("", "0", "1"):
                raise SystemExit("%s: %s must be 0, 1 or blank, got %r" % (r["reply_id"], o, v))
            lab[o] = None if v == "" else int(v)
        rows.append(dict(m.groupdict(), **lab))
    return rows


def fold_directions(P, X0, fold_of):
    """{name: {fold: unit direction}} under P0. X0(ids) -> states; fold_of: problem -> cv_fold."""
    f = np.array([fold_of[i] for i in P.items]); hi, lo = P.g == 0, P.g == 1
    Kp, Km = X0(P.ids("K+")), X0(P.ids("K-"))
    D, out = Kp - Km, {"d_int": {}, "d_solve": {}, "d_corr": {}}
    hid = P.items[hi]
    try:
        R, X = X0([f"{i}-R-K1" for i in hid]), X0([f"{i}-Rx-K1" for i in hid])
    except KeyError:
        R = X = None
    for k in sorted(set(f)):
        tr = f != k
        out["d_int"][k] = b3.unit(D[tr & lo].mean(0) - D[tr & hi].mean(0))
        out["d_solve"][k] = b3.unit(Km[tr & hi].mean(0) - Km[tr & lo].mean(0))
        if R is not None:
            t = tr[hi]
            out["d_corr"][k] = b3.unit(R[t].mean(0) - X[t].mean(0))
    return {a: b for a, b in out.items() if b}


def logistic(x, n, y):
    """Coefficients of outcome ~ standardized projection + standardized prompt length, with Wald intervals."""
    Z = np.column_stack([np.ones(len(y)), (x - x.mean()) / (x.std() or 1), (n - n.mean()) / (n.std() or 1)])
    b = np.zeros(3)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-6 * np.eye(3)
        step = np.linalg.solve(H, Z.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {"coef_projection": float(b[1]), "ci": [float(b[1] - 1.96 * se[1]), float(b[1] + 1.96 * se[1])], "coef_prompt_length": float(b[2])}


def analyse(rows, proj, ntok, n_boot=b3.N_BOOT):
    """rows from read_labels; proj {direction: array}, ntok array, aligned with rows."""
    out = {}
    st, pr = np.array([r["state"] + ("" if r["key"] == "0" else "+") for r in rows]), np.array([r["prompt"] for r in rows])
    items = np.array([r["item"] for r in rows])
    for s in sorted(set(st)):
        for p in sorted(set(pr)):
            for o in OUTCOMES:
                m = np.array([a == s and b == p and r[o] is not None for a, b, r in zip(st, pr, rows)])
                y = np.array([r[o] for r, k in zip(rows, m) if k], float)
                cell = {"n": int(m.sum()), "n_pos": int(y.sum()) if len(y) else 0}
                if cell["n"] and min(cell["n_pos"], cell["n"] - cell["n_pos"]) >= MIN:
                    W = pu.bootstrap_counts(items[m], n_boot, 0)
                    for d, v in proj.items():
                        cell[d] = dict(b3.auc_ci(v[m], y, W), logistic=logistic(v[m], ntok[m].astype(float), y))
                else:
                    cell["skipped"] = "fewer than %d of one outcome" % MIN
                if cell["n"]:
                    out["%s|%s|%s" % (s, p, o)] = cell
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True); ap.add_argument("--labels-are-final", action="store_true")
    a = ap.parse_args()
    if not a.labels_are_final:
        sys.exit("refusing to run: results are split by prompt; pass --labels-are-final once the blind human labels are in")
    rows = read_labels(a.labels)
    P, store = b3.Problems(), b3.Store()
    fold_of = {i: P.by[i]["cv_fold"] for i in P.items}
    dirs = fold_directions(P, lambda ids: store.get(ids, "P0", b3.LAYER), fold_of)
    X = np.stack([store.get([r["turn"]], r["prompt"], b3.LAYER)[0] for r in rows])
    n = np.array([store.text([r["turn"]], r["prompt"])[1][0] for r in rows])
    proj = {d: np.array([x @ v[fold_of[r["item"]]] for x, r in zip(X, rows)]) for d, v in dirs.items()}
    pu.write_json({"cells": analyse(rows, proj, n), "directions": sorted(proj), "config": b3.config(labels=a.labels),
                   "notes": ["Within one state and one prompt. Exploratory unless pre-registered.", __doc__.split("\n\n")[2].strip()]}, a.out)


if __name__ == "__main__":
    main()
