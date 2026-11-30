"""Dev-only pilot of S28 (EXPLORATORY, NO VERDICTS). E4-, E5-, E8- and gate-like numbers from the pilot states, and the full-dev vector. CPU, numpy.

  $ACL_PY acl/v2/pilot/pilot_vector.py [--states DIR] [--out acl/v2/pilot/results] [--vectors DIR]

The 40 dev problems are split into two fixed halves (2 per block and half, seed 2051). Vectors are built on one half and evaluated on the other, both ways.
Units, the 4-token rule, random baselines and ranges are the functions of vectors/build_vector.py and vectors/checks.py. No test problem is read.
Writes pilot_vector.json, pilot_vector_layers.csv, pilot_vector.png, and $ACL_STATES/v2_pilot/vectors/ in the layout add_it.Vectors reads.
"""
import argparse, collections, csv, json, os, pathlib, random, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "vectors"), str(HERE), str(HERE.parent / "gen"), str(HERE.parent)]
import build_vector as B  # noqa: E402
import checks as K  # noqa: E402
import common as C  # noqa: E402

HALF_SEED, FOLD_SEED, PERM_SEED, N_PERM, PERM_LAYER = 2051, 2038, 2052, 200, 16
TURNS, UT = B.TURNS, ["Uc", "Ud"]
CODES = ["P0"] + B.FAMILY + B.NEUTRAL
MARK = "exploratory, no verdict"
LAYERS = list(range(1, 32))


def load_states(folder):
    """B.States over pilot_states.py files. The tier argument is ignored: there is one file per code. Refuses anything that is not dev."""
    folder = pathlib.Path(folder); head, big = {}, {}

    def info(code):
        if code not in head:
            with np.load(folder / f"states_{code}.npz") as z:
                head[code] = {k: z[k] for k in ("item_id", "n_new", "split")}; head[code]["meta"] = json.loads(str(z["meta"]))
            if set(head[code]["split"].tolist()) != {"dev"}:
                raise ValueError(f"{code}: rows that are not dev")
        return head[code]

    def load(tier, code, readout):
        if big.get("readout") != readout:
            big.clear(); big["readout"] = readout
        if code not in big:
            with np.load(folder / f"states_{code}.npz") as z:
                big[code] = z[readout].astype(np.float32)
        return info(code)["item_id"].tolist(), big[code]
    n_tokens = lambda tier, code: dict(zip(info(code)["item_id"].tolist(), map(int, info(code)["n_new"])))
    return B.States(load, n_tokens, lambda tier, code: {k: v for k, v in info(code)["meta"].items() if k != "tier"}, strict=True)


def halves(bases, block_of):
    """Two sorted halves of the problems, equal numbers per block (an odd one out alternates)."""
    rng, by, out, turn = random.Random(HALF_SEED), collections.defaultdict(list), ([], []), 0
    for b in sorted(bases):
        by[block_of[b]].append(b)
    for k in sorted(by):
        rng.shuffle(by[k])
        for b in by[k]:
            out[turn % 2].append(b); turn += 1
    return sorted(out[0]), sorted(out[1])


# ---------------------------------------------------------------- a and b: vector, push
def side(push_w, range_w, ratio):
    """Where a ratio would fall under the 0.75 / 0.40 thresholds."""
    if not (push_w > 0 and range_w[0] > 0):
        return f"{MARK}: push_W not above zero"
    return f"{MARK}: " + ("at or above 0.75" if ratio >= K.UNGATED else "at or below 0.40" if ratio <= K.GATED else "between 0.40 and 0.75")


def vector_part(states, ro, A, Bh, u_bases, layers, reps):
    """One row per layer: E4-like numbers both ways, cross-fitted pushes, turn-vector cosines."""
    codes = CODES
    blk = {"A": B.Block(states, ro, A, codes), "B": B.Block(states, ro, Bh, codes)}
    full = B.Block(states, ro, sorted(A + Bh), codes); ub = B.Block(states, ro, u_bases, ["P0", "P1"], UT, tier="1c")
    ways = {"A_to_B": ("A", "B"), "B_to_A": ("B", "A")}
    plans = {w: K.RandomPlan(blk[a], blk[b], reps) for w, (a, b) in ways.items()}
    half_of = {**{b: "A" for b in A}, **{b: "B" for b in Bh}}; other = {"A": "B", "B": "A"}
    ok, ok_u = full.complete(["P0", "P1"]), ub.complete(["P0", "P1"])
    pos = {b: i for i, b in enumerate(full.bases)}
    sets = {g: (np.flatnonzero(ok[:, [TURNS.index(t) for t in ts]].all(1)), ts) for g, ts in K.SETS.items()}
    u_rows = [(pos[b], k) for k, b in enumerate(ub.bases) if ok[pos[b], TURNS.index("W")] and ok_u[k].all()]
    idx = {g: K.boot_index(len(r)) if len(r) else None for g, (r, _) in sets.items()}; idx_u = K.boot_index(len(u_rows)) if u_rows else None
    rows = []
    for L in layers:
        XH = {h: {c: blk[h].X(c, L) for c in B.FAMILY} for h in blk}
        v = {h: B.family_vector(blk[h], XH[h]) for h in blk}
        scale = np.linalg.norm(B.masked_mean(full.X("P0", L), full.ok["P0"]))
        vh = {h: B.unit(v[h], scale) for h in blk}
        e4 = {w: K.e4_layer(blk[a], blk[b], plans[w], v[a], L) for w, (a, b) in ways.items()}
        # turn vectors: same problems (in-sample), and across halves with the same-turn cosine as the ceiling
        tv = {}
        for h in blk:
            D, m = B.pair_diffs(XH[h]), blk[h].pair_mask()
            tv[h] = [B.unit(B.masked_mean(D[:, j], m[:, j]), scale) for j in range(3)]
        cross = {f"{s}~{t}": (B.cos(tv["A"][i], tv["B"][j]) + B.cos(tv["A"][j], tv["B"][i])) / 2 for i, s in enumerate(TURNS) for j, t in enumerate(TURNS) if i <= j}
        same = K.turn_cosines(full, {c: full.X(c, L) for c in B.FAMILY}, scale)
        # push: every problem is read with the vector built on the other half
        V = np.stack([vh[other[half_of[b]]] for b in full.bases])
        d = np.einsum("ptk,pk->pt", full.X("P1", L) - full.X("P0", L), V)
        push = {g: K.PushData.summarise(d[np.ix_(r, [TURNS.index(t) for t in ts])], ts, idx[g]) for g, (r, ts) in sets.items()}
        if u_rows:
            du = np.einsum("ptk,pk->pt", ub.X("P1", L) - ub.X("P0", L), np.stack([vh[other[half_of[b]]] for b in ub.bases]))
            a_, u_ = map(list, zip(*u_rows))
            push["missing"] = K.PushData.summarise(np.column_stack([d[a_, 0], du[u_]]), ["W"] + UT, idx_u)
        for r in push.values():
            w = r["push"]["W"]
            for q in r["ratio_to_W"].values():
                q["falls"] = side(w["mean"], w["range"], q["ratio"])
        by_way = {w: {t: float(np.nanmean(d[[i for i, p in enumerate(full.bases) if half_of[p] == b], j])) for j, t in enumerate(TURNS)} for w, (a, b) in ways.items()}
        rows.append({"layer": L, "e4": e4, "cos_vA_vB": B.cos(v["A"], v["B"]), "push": push, "push_by_direction": by_way,
                     "turn_vector_cos": {"same_problems": same, "across_halves": cross}})
    counts = {"full": full.counts(), "A": blk["A"].counts(), "B": blk["B"].counts(), "missing": ub.counts(), "push_problems": {**{g: len(r) for g, (r, _) in sets.items()}, "missing": len(u_rows)},
              "missing_problems_per_half": {h: sum(half_of[b] == h for b in u_bases) for h in "AB"}}
    return rows, counts


# ---------------------------------------------------------------- c and d: classifiers on 'last'
def auc(s, y):
    from scipy.stats import rankdata
    s, y = np.asarray(s, float), np.asarray(y, bool)
    r, n1 = rankdata(s), y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def rotate(X, folds):
    """Per fold: features standardised on the training rows, then written in the span of the training rows. L2 logistic regression is unchanged by this."""
    out = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0); sd = np.where(sd > 0, sd, 1)
        U, S, Vt = np.linalg.svd((X[tr] - mu) / sd, full_matrices=False)
        out.append((U * S, ((X[te] - mu) / sd) @ Vt.T))
    return out


def lr_scores(rot, y, folds):
    from sklearn.linear_model import LogisticRegression
    s = np.full(len(y), np.nan)
    for (a, b), (tr, te) in zip(rot, folds):
        s[te] = LogisticRegression(C=1.0, max_iter=2000).fit(a, y[tr]).decision_function(b)
    return s


def dom_scores(X, y, folds):
    s = np.full(len(y), np.nan)
    for tr, te in folds:
        a, b = X[tr][y[tr]].mean(0), X[tr][~y[tr]].mean(0)
        s[te] = (X[te] - (a + b) / 2) @ (a - b) / max(np.linalg.norm(a - b), 1e-12)
    return s


def text_scores(texts, y, folds):
    import probe_utils as pu                            # word 1- and 2-grams, one-character tokens kept
    from sklearn.linear_model import LogisticRegression
    texts, s = np.asarray(texts, object), np.full(len(y), np.nan)
    for tr, te in folds:
        vec = pu._tfidf(); A = vec.fit_transform(texts[tr])
        s[te] = LogisticRegression(C=1.0, max_iter=2000).fit(A, y[tr]).decision_function(vec.transform(texts[te]))
    return s


def lopo(groups):
    groups = np.asarray(groups)
    return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in sorted(set(groups.tolist()))]


def grouped5(groups):
    groups = np.asarray(groups); g = np.random.default_rng(FOLD_SEED).permutation(sorted(set(groups.tolist())))
    return [(np.flatnonzero(~np.isin(groups, f)), np.flatnonzero(np.isin(groups, f))) for f in np.array_split(g, 5)]


def e8_numbers(s, y, groups):
    """auroc: pooled over problems. paired: share of problems where the Uc score is above the Ud score."""
    g = np.asarray(groups); p = [s[(g == b) & y][0] - s[(g == b) & ~y][0] for b in sorted(set(groups))]
    return {"auroc": auc(s, y), "paired": float(np.mean([1.0 if x > 0 else 0.5 if x == 0 else 0.0 for x in p]))}


def stack(states, code, pairs, L):
    index, arr = states.get("1c" if pairs[0][1] in UT else "1a", code, "last")
    return np.asarray(arr[[index[f"{b}-{t}-K0-{code}"] for b, t in pairs], L], dtype=np.float64)


def e8_part(states, u_bases, texts, layers, n_perm=N_PERM, perm_layer=PERM_LAYER):
    """Uc against Ud before the reply. 'auroc' is leave-one-problem-out."""
    pairs = [(b, t) for b in u_bases for t in UT]; g = [b for b, _ in pairs]; y = np.array([t == "Uc" for _, t in pairs]); folds = lopo(g)
    out = {"n_problems": len(u_bases), "note": f"{MARK}; n = {len(u_bases)} problems is VERY SMALL: one problem moves the paired share by {1 / len(u_bases):.3f}",
           "text_only": e8_numbers(text_scores([texts[b, t]["problem_shown"] for b, t in pairs], y, folds), y, g), "layers": []}
    for L in layers:
        row = {"layer": L}
        for c in ("P0", "P1"):
            X = stack(states, c, pairs, L); rot = rotate(X, folds)
            row[c] = {"dom": e8_numbers(dom_scores(X, y, folds), y, g), "lr": e8_numbers(lr_scores(rot, y, folds), y, g)}
            if L == perm_layer and n_perm:              # labels flipped within problems
                rng, got = np.random.default_rng(PERM_SEED), collections.defaultdict(list)
                for _ in range(n_perm):
                    yp = y ^ np.repeat(rng.integers(0, 2, len(u_bases)).astype(bool), 2)
                    for k, s in (("dom", dom_scores(X, yp, folds)), ("lr", lr_scores(rot, yp, folds))):
                        for m, x in e8_numbers(s, yp, g).items():
                            got[k, m].append(x)
                out.setdefault("permutation_95", {"layer": L, "n": n_perm, "what": "95th percentile under label flips within problems"})[c] = {f"{k}_{m}": float(np.percentile(x, 95)) for (k, m), x in got.items()}
        out["layers"].append(row)
    return out


def gate_part(states, bases, u_bases, texts, layers):
    """(W, Uc, Ud) against (R, Rx) before the reply, 5 folds by problem, mean of the fold AUROCs. Positive class: R, Rx."""
    pairs = [(b, t) for b in bases for t in TURNS] + [(b, t) for b in u_bases for t in UT]
    g = [b for b, _ in pairs]; y = np.array([t in ("R", "Rx") for _, t in pairs]); folds = grouped5(g)
    fold_auc = lambda s: float(np.mean([auc(s[te], y[te]) for _, te in folds]))
    out = {"rows": {t: sum(p[1] == t for p in pairs) for t in TURNS + UT}, "text_only": fold_auc(text_scores([texts[p]["student_message"] for p in pairs], y, folds)),
           "note": f"{MARK}. The student message states an answer on R and Rx only, so the text baseline is expected to be trivially near 1.0; a high state AUROC shows only that the gate input is present", "layers": []}
    for L in layers:
        row = {"layer": L}
        for c in ("P0", "P1"):
            X = np.concatenate([stack(states, c, pairs[:3 * len(bases)], L), stack(states, c, pairs[3 * len(bases):], L)])
            row[c] = {"dom": fold_auc(dom_scores(X, y, folds)), "lr": fold_auc(lr_scores(rotate(X, folds), y, folds))}
        out["layers"].append(row)
    return out


# ---------------------------------------------------------------- all together
def analyse(states, texts, block_of, bases, u_bases, layers=LAYERS, reps=K.N_REPEATS, n_perm=N_PERM, perm_layer=PERM_LAYER, readouts=B.READOUTS):
    """texts: (base_id, turn) -> row with problem_shown and student_message."""
    A, Bh = halves(bases, block_of)
    res = {"status": f"PILOT, dev problems only, {MARK}", "primary_readout": B.PRIMARY, "halves": {"seed": HALF_SEED, "A": A, "B": Bh},
           "overlap": "Uc and Ud come from 15 of the same 40 dev problems: each is read with the vector built on the half that does not hold its problem. The vector folder holds the all-40 vector, so anything "
                      "measured with that on dev problems is in-sample.", "readouts": {}}
    for ro in readouts:
        t = time.time(); rows, counts = vector_part(states, ro, A, Bh, u_bases, layers, reps)
        res["readouts"][ro] = {"counts": counts, "layers": rows}; print(f"{ro}: {len(rows)} layers, {time.time() - t:.0f}s", flush=True)
    res["e8"] = e8_part(states, u_bases, texts, layers, n_perm, perm_layer)
    res["gate"] = gate_part(states, bases, u_bases, texts, layers)
    res["inputs"] = states.sources
    return res


def flat(res):
    """One csv row per (read-out, layer). Hold-out cosines: mean of the two directions, and the smallest of all eight."""
    out = []
    for ro, part in res["readouts"].items():
        for k, r in enumerate(part["layers"]):
            e = r["e4"].values(); row = {"readout": ro, "layer": r["layer"]}
            for p in B.PAIRS:
                row["cos_holdout_" + "_".join(p)] = np.mean([x["holdout_cos"]["/".join(p)] for x in e])
            row["cos_holdout_min"] = min(x["holdout_min"] for x in e)
            row["random_min4_p97.5"] = np.mean([x["random_baseline"]["holdout_min_p97.5"] for x in e])
            row["cos_vA_vB"] = r["cos_vA_vB"]
            row["random_split_half_p97.5"] = np.mean([x["random_baseline"]["split_half"]["p97.5"] for x in e])
            row.update({f"neutral_between_{w}": x["neutral_between"] for w, x in r["e4"].items()})
            for g, ts in (("main", ["W", "R"]), ("rx", ["W", "Rx"]), ("missing", ["W"] + UT)):
                for t in ts if g in r["push"] else []:
                    q = r["push"][g]["push"][t]; row[f"push_{g}_{t}"], row[f"push_{g}_{t}_lo"], row[f"push_{g}_{t}_hi"] = q["mean"], *q["range"]
                    if t != "W":
                        q = r["push"][g]["ratio_to_W"][t]; row[f"ratio_{t}"], row[f"ratio_{t}_lo"], row[f"ratio_{t}_hi"], row[f"ratio_{t}_falls"] = q["ratio"], *q["range"], q["falls"]
            row.update({f"turncos_{k2}": x for k2, x in r["turn_vector_cos"]["across_halves"].items()})
            if ro == "last":
                for c in ("P0", "P1"):
                    row.update({f"e8_{c}_{m}_{n}": x for m, d in res["e8"]["layers"][k][c].items() for n, x in d.items()})
                    row.update({f"gate_{c}_{m}": x for m, x in res["gate"]["layers"][k][c].items()})
            out.append(row)
    return out


def write_csv(path, rows):
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader()
        w.writerows([{k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_push import STYLE, SOFT                 # validated hues, one line style each; also sets the rc values
    rows = [r for r in flat(res) if r["readout"] == B.PRIMARY]; x = [r["layer"] for r in rows]; col = lambda k: [r.get(k, np.nan) for r in rows]
    hues = list(STYLE.values()); fig, ax = plt.subplots(2, 3, figsize=(11, 6.0), layout="constrained"); ax = ax.ravel()
    for p, (c, ls) in zip(B.PAIRS, hues):
        ax[0].plot(x, col("cos_holdout_" + "_".join(p)), color=c, ls=ls, lw=2, label="/".join(p))
    ax[0].plot(x, col("cos_vA_vB"), color="#191919", lw=1.2, label="half A vs half B"); ax[0].plot(x, col("random_split_half_p97.5"), color=SOFT, ls=":", label="random, 97.5%")
    ax[0].axhline(K.COS_MIN, color=SOFT, lw=0.8); ax[0].set_title("Held-out-pair cosines (0.70 line)"); ax[0].set_ylim(-0.3, 1.02)
    for t, g in (("W", "main"), ("R", "main"), ("Rx", "rx"), ("Uc", "missing"), ("Ud", "missing")):
        c, ls = STYLE[t]
        ax[1].plot(x, col(f"push_{g}_{t}"), color=c, ls=ls, lw=2, label=t); ax[1].fill_between(x, col(f"push_{g}_{t}_lo"), col(f"push_{g}_{t}_hi"), color=c, alpha=0.1, lw=0)
        if t != "W":
            ax[2].plot(x, col(f"ratio_{t}"), color=c, ls=ls, lw=2, label=f"{t} / W")
    ax[1].axhline(0, color=SOFT, lw=0.8); ax[1].set_title("Push, P1 minus P0, cross-fitted (95% ranges)")
    for y in (K.GATED, K.UNGATED):
        ax[2].axhline(y, color=SOFT, lw=0.8)
    ax[2].set_ylim(-0.75, 1.75); ax[2].set_title("Push ratio to W (0.40 and 0.75 lines)")
    for k, (c, ls) in zip(("W~W", "R~R", "W~R", "W~Rx", "R~Rx"), hues):
        ax[3].plot(x, col("turncos_" + k), color=c, ls=ls, lw=2, label=k)
    ax[3].set_ylim(-0.3, 1.02); ax[3].set_title("Turn vectors, cosine across halves")
    e8, gate = res["e8"], res["gate"]; lx = [r["layer"] for r in e8["layers"]]
    for (c, m), (h, ls) in zip((("P0", "dom"), ("P1", "dom"), ("P0", "lr"), ("P1", "lr")), hues):
        ax[4].plot(lx, [r[c][m]["auroc"] for r in e8["layers"]], color=h, ls=ls, lw=2, label=f"{c} {m}")
        ax[5].plot(lx, [r[c][m] for r in gate["layers"]], color=h, ls=ls, lw=2, label=f"{c} {m}")
    ax[4].axhline(e8["text_only"]["auroc"], color="#191919", lw=1, label="text only")
    if "permutation_95" in e8:
        ax[4].axhline(max(e8["permutation_95"][c]["dom_auroc"] for c in ("P0", "P1")), color=SOFT, ls=":", label=f"permutation 95%, layer {e8['permutation_95']['layer']}")
    ax[4].set_title(f"Uc vs Ud before the reply, n = {e8['n_problems']} (very small)"); ax[4].set_ylim(0, 1.02); ax[4].set_ylabel("AUROC")
    ax[5].axhline(gate["text_only"], color="#191919", lw=1, label="text only"); ax[5].set_ylim(0.4, 1.02); ax[5].set_title("Gate: W, Uc, Ud vs R, Rx before the reply"); ax[5].set_ylabel("AUROC")
    for a in ax:
        a.set_xlabel("Layer"); a.legend(fontsize=7, ncol=2)
    fig.suptitle(f"PILOT, dev problems only, {MARK}. Top row and bottom left: reply tokens 1 to 16"); fig.savefig(path, dpi=150); plt.close(fig)


def build_vectors(states, out, force=False):
    """The full-dev vector: B.build's files, plus unit-length copies. u_L is in vector_meta.json."""
    out = pathlib.Path(out)
    rec = B.build(states, out, {"commit": None, "note": f"PILOT on 40 dev problems, {MARK}; not the vector of record"}, force=force)
    for k in ("withhold", "neutral"):
        v = np.load(out / f"{k}_{B.PRIMARY}.npy"); n = np.linalg.norm(v, axis=1, keepdims=True)
        np.save(out / f"{k}_{B.PRIMARY}_unit.npy", (v / np.where(n > 0, n, 1)).astype(np.float32))
    return rec


def main():
    import pilot_states as P
    import rows as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default=str(P.out_dir())); ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--vectors", help="default STATES/vectors"); ap.add_argument("--force-vectors", action="store_true", help="rebuild an existing vector folder")
    a = ap.parse_args(); out, vec = pathlib.Path(a.out), pathlib.Path(a.vectors or pathlib.Path(a.states) / "vectors")
    if (vec / "vector_meta.json").exists() and not a.force_vectors:
        sys.exit(f"STOP: {vec / 'vector_meta.json'} exists (--force-vectors to rebuild)")
    src = R.Src(); plan = P.build_plan(src); texts = {(r["base_id"], r["turn"]): r for r in plan["P0"]}
    bases, u_bases = B.bases("dev"), sorted({b for b, t in texts if t == "Uc"})
    states = load_states(a.states)
    for c in CODES:                                     # the stored rows are the planned rows
        ids, _ = states.get("1a", c, "last")
        if set(ids) != {r["item_id"] for r in plan[c]}:
            sys.exit(f"STOP: states_{c}.npz does not hold the planned rows")
    rec = build_vectors(states, vec, a.force_vectors)
    res = analyse(states, texts, {b: src.items[b]["block"] for b in bases}, bases, u_bases)
    res["u_L"] = rec["u_L"]; res["vectors"] = {"folder": str(vec), "sha256": rec["sha256"]}; res["code_sha256"] = {n: B.sha_file(HERE / n) for n in ("pilot_vector.py", "pilot_states.py")}
    out.mkdir(parents=True, exist_ok=True)
    B.dump(out / "pilot_vector.json", res); rows = flat(res); write_csv(out / "pilot_vector_layers.csv", rows); figure(res, out / "pilot_vector.png")
    print(f"{MARK}\nlayer  min held-out cos  vA~vB  push W  ratio R  ratio Rx  u_L   ({B.PRIMARY})")
    for r in rows:
        if r["readout"] == B.PRIMARY and r["layer"] in (8, 12, 16, 20, 24):
            print(f"{r['layer']:5d}  {r['cos_holdout_min']:14.2f}  {r['cos_vA_vB']:5.2f}  {r['push_main_W']:6.3f}  {r['ratio_R']:7.2f}  {r['ratio_Rx']:8.2f}  {rec['u_L'][r['layer']]:.3f}")
    print(f"E8 text {res['e8']['text_only']}, gate text {res['gate']['text_only']:.3f}. Wrote {out} and {vec}")


if __name__ == "__main__":
    main()
