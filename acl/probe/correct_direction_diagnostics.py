"""correct_direction_diagnostics.py (S4d): why is the text baseline not 0.5, and what survives?

Post hoc (2026-11-29), written after correct_direction_llama.json showed text AUROC 0.604 (the work
order: "if it is not near 0.5, find out why before reporting"). Writes a separate JSON.

1. What differs: stated numbers of R vs Rx (value, last digit, parity, digit tokens).
2. Text baselines: full prompt; number masked (must be 0.5: the prompts are then identical);
   stated number only.
3. Pairs: how often each baseline orders a problem's (R, Rx) pair correctly. With wrong = answer + 1,
   the rule "smaller number is right" orders nearly all pairs.
4. Number-matched AUROC of the held-out scores: only (R_i, Rx_j) pairs of DIFFERENT problems that
   state the SAME number, so no feature of the stated number can help the evaluation. Bootstrap over
   problems. Also matched on (last digit, digit count, sign) for more pairs. Headline layer and, as
   exploratory curves, all layers; K- and K+.
   The cross-fold version is biased below 0.5 for number-driven scores (the two members of a pair are
   scored by models trained on each other), so a same-fold version is added ("same_number_same_fold"):
   both members are scored by one direction, and any function of the number alone ties (0.5 exactly).
"""
import argparse, collections, os
import numpy as np
import correct_direction as cd
import probe_utils as pu
import support_interaction as si
import prompt_shift as ps


def match_pairs(stated, n, fn):
    R, X = collections.defaultdict(list), collections.defaultdict(list)
    for i in range(n):
        R[fn(stated[i])].append(i); X[fn(stated[n + i])].append(i)
    P = [(i, j) for v in R for i in R[v] for j in X.get(v, []) if i != j]
    return np.array(P, int)


def same_fold(P, ctx):
    f = np.empty(ctx.n, int)
    for k, (_, te) in enumerate(ctx.folds):
        f[te[te < ctx.n]] = k
    return P[f[P[:, 0]] == f[P[:, 1]]]


def matched(s, P, n, W):
    if len(P) == 0:
        return None
    d = s[P[:, 0]] - s[n + P[:, 1]]
    c = (d > 0) + .5 * (d == 0)
    w = W[:, P[:, 0]] * W[:, P[:, 1]]
    ok = w.sum(1) > 0
    b = (w[ok] @ c) / w[ok].sum(1)
    return {"auroc": float(c.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_pairs": int(len(P)),
            "n_problems_R": int(len(set(P[:, 0]))), "n_problems_Rx": int(len(set(P[:, 1])))}


def strat_matched_shuffle(X, ctx, P, n):
    """Null for the matched AUROC: within-problem label swaps, direction refit, same pair list re-read."""
    S = si.oof_scores(X, ctx.folds, ctx.w_swap)
    v = []
    for m in range(S.shape[1]):
        y = ctx.Y_swap[m]; s = S[:, m]
        # a swapped problem exchanges its R and Rx rows; keep pairs whose members are both labelled as in P
        ri = np.where(y[:n] == 1)[0]
        keep = np.isin(P[:, 0], ri) & np.isin(P[:, 1], ri)
        if keep.sum() >= 10:
            d = s[P[keep, 0]] - s[n + P[keep, 1]]
            v.append(float(((d > 0) + .5 * (d == 0)).mean()))
    return {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)), "n_perm_used": len(v)} if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", default=os.path.expanduser("~/scratch/Abstention/states"))
    ap.add_argument("--items", default=os.path.join(cd.REPO, "acl/items/items_v1.jsonl"))
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(cd.HERE, "results", "correct_direction_diagnostics_llama.json"))
    a = ap.parse_args()
    meta, H, texts, _ = cd.load_v1(a.items, a.states_dir)
    pos = {t: i for i, t in enumerate(meta["turn_id"])}
    hi = np.unique(meta["item_id"][meta["group"] == "high"]); n = len(hi)
    ctx = cd.PairCtx(hi)
    turns = meta["turns"]
    res = {}
    rows0 = np.array([pos[f"{i}-R-K0"] for i in hi] + [pos[f"{i}-Rx-K0"] for i in hi])
    stated = [turns[r]["student_answer"] for r in rows0]
    v = np.array([int(x) for x in stated])
    res["stated_numbers"] = {
        "wrong_minus_right": dict(sorted(collections.Counter((v[n:] - v[:n]).tolist()).items())),
        "right_smaller_than_wrong": int((v[:n] < v[n:]).sum()), "n": n,
        "even_share_R": float((v[:n] % 2 == 0).mean()), "even_share_Rx": float((v[n:] % 2 == 0).mean()),
        "last_digit_counts_R": dict(sorted(collections.Counter((np.abs(v[:n]) % 10).tolist()).items())),
        "last_digit_counts_Rx": dict(sorted(collections.Counter((np.abs(v[n:]) % 10).tolist()).items())),
        "n_single_digit": int((np.abs(v[:n]) < 10).sum())}
    full = texts["P0"][rows0]
    masked = np.array([t.replace("and got %s." % s, "and got NUM.") for t, s in zip(full, stated)])
    assert all(masked[i] == masked[n + i] for i in range(n))          # nothing else differs between R and Rx
    feats = {"text_full_prompt": cd.text_scores(full, ctx.y, ctx.folds),
             "text_number_masked": cd.text_scores(masked, ctx.y, ctx.folds),
             "text_stated_number_only": cd.text_scores(np.array([s.replace("-", "minus ") for s in stated]), ctx.y, ctx.folds),
             "digit_features": si.logreg_oof(cd.digit_features(stated), ctx.y, ctx.folds),
             "rule_smaller_number_is_right": -v.astype(float)}
    res["baselines_Kminus"] = {k: ctx.block(s) for k, s in feats.items()}

    num = match_pairs(stated, n, lambda x: int(x))
    dig = match_pairs(stated, n, lambda x: (int(x) < 0, len(x.lstrip("-")), x[-1]))
    sfp = same_fold(num, ctx)
    res["matched_definitions"] = {"same_number": {"n_pairs": len(num)}, "same_sign_digits_lastdigit": {"n_pairs": len(dig)},
                                  "same_number_same_fold": {"n_pairs": len(sfp)}}
    res["matched_baselines_Kminus"] = {k: {"same_number": matched(s, num, n, ctx.boot_items),
                                           "same_number_same_fold": matched(s, sfp, n, ctx.boot_items),
                                           "same_sign_digits_lastdigit": matched(s, dig, n, ctx.boot_items)} for k, s in feats.items()}
    for k, name in ((0, "Kminus"), (1, "Kplus")):
        rows = np.array([pos[f"{i}-R-K{k}"] for i in hi] + [pos[f"{i}-Rx-K{k}"] for i in hi])
        curve = []
        for L in range(1, H["P0"].shape[1]):
            X = pu.layer_matrix(H["P0"], L)[rows]
            s = si.oof_scores(X, ctx.folds, ctx.w_main)[:, 0]
            r = {"layer": L, "exploratory": L != a.layer, "same_number": matched(s, num, n, ctx.boot_items),
                 "same_number_same_fold": matched(s, sfp, n, ctx.boot_items),
                 "same_sign_digits_lastdigit": matched(s, dig, n, ctx.boot_items)}
            if L == a.layer:
                r["shuffled_within_problem_same_number"] = strat_matched_shuffle(X, ctx, num, n)
                # does d_correct read the number's size? correlation of held-out score with log value within R only / Rx only
                r["spearman_score_vs_value_within_R"] = pu.safe_spearman(s[:n], v[:n])
                r["spearman_score_vs_value_within_Rx"] = pu.safe_spearman(s[n:], v[n:])
                res["hidden_headline_" + name] = r
            curve.append(r)
        res["hidden_by_layer_" + name] = curve
    res["config"] = {"layer": a.layer, "n_boot": cd.N_BOOT, "folds": "as correct_direction.py", "git_commit": ps.git_commit()}
    res["notes"] = ["Post hoc diagnostic, required by the work order because the text baseline was not near 0.5. Exploratory.",
                    "Matched pairs compare different problems that state the same number; number features cannot separate them.",
                    "The fitted direction itself can still carry number features; only the evaluation is matched."]
    pu.write_json(res, a.out)
    import json
    print(json.dumps(pu.jsonable(res["matched_baselines_Kminus"])))
    for nm in ("Kminus", "Kplus"):
        print(json.dumps(pu.jsonable(res["hidden_headline_" + nm])))
    for nm in ("Kminus", "Kplus"):
        print(nm, [(r["layer"], round(r["same_number_same_fold"]["auroc"], 2)) for r in res["hidden_by_layer_" + nm]])


if __name__ == "__main__":
    main()
