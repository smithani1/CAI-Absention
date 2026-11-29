"""answer_key_classifiers.py (Sahil's added line): text-only, state-only and stacked classifiers for the answer-key question, with paired difference intervals. EXPLORATORY.

Reading 1 (primary): hard (1) vs easy (0) from what the answer key adds over the dummy note. State = h(K+) - h(Kn) (P0); text A = full answer-key prompt; text B = the two notes only.
Reading 2: answer key (1) vs dummy note (0), 480 conversations, problems kept together; text = full prompt.
Models = nested_logit of S4c, unchanged. Layers 1-32, headline 16. Added for context (not in the order): state h(K+) itself with text A.
"""
import argparse, os, time
import numpy as np
import b4_utils as b4
import b3_utils as b3
import solvability_graded as sg
from b3_utils import pu, si


def std_single(kind, X, y, ids, gr, folds):
    """Single model, test scores of a fold standardized with that fold's inner out-of-fold mean and SD (as the stacker does with its inputs). Amendment 3, post hoc."""
    out = np.full(len(y), np.nan)
    for tr, te in folds:
        S = sg.inner_logit(kind, X, y, ids, gr, tr); j = sg.pick_C(S, y[tr]); a, b = sg.prep(kind, X, tr, te); sd = S[j].std()
        out[te] = (sg.logit_scores(a, y[tr], b, sg.CS[j]) - S[j].mean()) / (sd if sd > 0 else 1.0)
    return out


def like_for_like(sc, T, X, y, ids, gr, folds, W):
    t, h = std_single("text", T, y, ids, gr, folds), std_single("hidden", X, y, ids, gr, folds); q = {"text_only": b3.auc_ci(t, y, W), "state_only": b3.auc_ci(h, y, W), "stacked": b3.auc_ci(sc["stacked"], y, W)}
    q["differences"] = {"stacked_minus_text": b3.diff(sc["stacked"], t, y, W), "state_minus_text": b3.diff(h, t, y, W), "stacked_minus_state": b3.diff(sc["stacked"], h, y, W)}
    q["fold_sd_of_raw_scores"] = {k: [float(sc[s][te].std()) for _, te in folds] for k, s in (("text", "text"), ("state", "hidden"))}
    return q


def trio(T, X, y, ids, gr, folds, W):
    sc, ch = sg.nested_logit(["text", "hidden"], [T, X], y, ids, gr, folds, stack=True)
    r = {k: b3.auc_ci(sc[s], y, W) for k, s in (("text_only", "text"), ("state_only", "hidden"), ("stacked", "stacked"))}
    r["differences"] = {f"{a}_minus_{b}": b3.diff(sc[x], sc[z], y, W) for a, b, x, z in (("stacked", "text", "stacked", "text"), ("state", "text", "hidden", "text"), ("stacked", "state", "stacked", "hidden"))}
    r["chosen_C"] = ch; r["like_for_like_post_hoc"] = like_for_like(sc, T, X, y, ids, gr, folds, W); return r


def layer(l):
    S = b4._G; P = S["P"]; h = {k: v[:, l] for k, v in S["h"].items()}; D = h["K+"] - h["Kn"]; out = {"layer": l}
    out["reading1_textA"] = trio(S["TA"], D, P.g, P.items, P.group, P.folds, P.W); out["reading1_textB"] = trio(S["TB"], D, P.g, P.items, P.group, P.folds, P.W)
    out["context_state_K+_textA"] = trio(S["TA"], h["K+"], P.g, P.items, P.group, P.folds, P.W)
    out["reading2"] = trio(S["T2"], np.r_[h["K+"], h["Kn"]], S["y2"], S["id2"], S["gr2"], S["f2"], S["W2"])
    return out


def s4c_check():
    """Same diagnostic for batch 2's S4c part 2 (items_v0, K-, P0): high vs low from problem text and K- state."""
    meta = pu.load_prompts(b3.STATES, "llama", need=("P0",), check_others=False)["P0"]; X = pu.layer_matrix(pu.load_H(meta), sg.LAYER); items = {}
    for r in sg.read_jsonl(sg.ITEMS):
        items.setdefault(r["item_id"], r)
    m = (meta["key"] == 0) & (((meta["group"] == "high") & (meta["state"] == "W")) | ((meta["group"] == "low") & (meta["state"] == "Uk"))); rows = np.where(m)[0]; rows = rows[np.argsort(meta["item_id"][rows], kind="mergesort")]
    ids, gr = meta["item_id"][rows], meta["group"][rows]; T = np.array([items[i]["problem"] for i in ids]); y = (gr == "high").astype(int); folds = sg.strat_problem_folds(ids, gr, sg.K, sg.SEED)
    return trio(T, X[rows], y, ids, gr, folds, pu.bootstrap_counts(ids, b3.N_BOOT, 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--layers", type=int, nargs="*", default=b4.LAYERS); ap.add_argument("--out", default=os.path.join(b4.RES, "answer_key_classifiers_llama.json")); a = ap.parse_args(); t0 = time.time()
    P, st = b4.Problems(), b4.Store(); h = {k: b4.stack(st, P, k, "P0") for k in ("K+", "Kn")}; T = {k: st.text(P.ids(k), "P0")[0] for k in h}
    import json
    by = dict({r["turn_id"]: r for r in b3.items_v2()}, **{r["turn_id"]: r for r in (json.loads(x) for x in open(os.path.join(b3.REPO, "acl/items/notes_s4e.jsonl")))})
    TB = np.array([by[p]["tutor_note"] + "\n" + by[n]["tutor_note"] for p, n in zip(P.ids("K+"), P.ids("Kn"))]); id2 = np.r_[P.items, P.items]; gr2 = np.r_[P.group, P.group]
    f2 = [(np.r_[tr, tr + 240], np.r_[te, te + 240]) for tr, te in P.folds]
    L = b4.pmap(layer, a.layers, a.procs, P=P, h=h, TA=T["K+"], TB=TB, T2=np.r_[T["K+"], T["Kn"]], y2=np.r_[np.ones(240, int), np.zeros(240, int)], id2=id2, gr2=gr2, f2=f2, W2=pu.bootstrap_counts(id2, b3.N_BOOT, 0))
    hl = {r["layer"]: r for r in L}[b3.LAYER]
    pu.write_json({"layer16": hl, "s4c_batch2_check": s4c_check(), "by_layer": L, "config": b4.config(model="solvability_graded.nested_logit (S4c), unchanged"), "notes": [__doc__.strip()]}, a.out)
    for k in hl:
        if k != "layer":
            print(k, {m: round(hl[k][m]["auroc"], 3) for m in ("text_only", "state_only", "stacked")}, {d: [round(v["diff"], 3)] + [round(x, 3) for x in v["ci"]] for d, v in hl[k]["differences"].items()})
    print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
