"""note_contributions.py (B4-3): which note carries the interaction, using the no-note condition K0 (code N0 here).
Own cross-fitted interaction AUROC for (K+ - K0), (K- - K0), (Kn - K0), P0 (read) and P1 (reported). EXPLORATORY; rule in prereg_batch4.md. Layers 1-32, headline 16."""
import argparse, os, time
import numpy as np
import b4_utils as b4
import b3_utils as b3
from b3_utils import pu, si

NOTES = ["K+", "K-", "Kn"]


def one(D, g, folds, W, n_null=b3.N_NULL):
    w = si.main_weights(g, folds); s = b3.oof(D, D, folds, w)[:, 0]
    S = b3.oof(D, D, folds, si.data_random_weights(folds, len(g), n_null, si.RANDOM_SEED)); R = np.random.default_rng(si.RANDOM_SEED).standard_normal((200, D.shape[1]))
    G = si.shuffle_labels(g, b3.N_PERM, 0); Ss = b3.oof(D, D, folds, [si.diff_weights(G, tr, len(g)) for tr, _ in folds])
    return dict(b3.auc_ci(s, g, W), data_subspace_null=b3.null_summary(S, g), minus_null95=b3.diff_vs_null95(s, S, g, W), random_dirs=b3.null_summary(D @ R.T, g), shuffled=si.mean95(si.col_aurocs(Ss, G))), s


def reading(r):
    up = {k: r[k]["auroc"] > r[k]["data_subspace_null"]["p95"] for k in NOTES}
    return ("no-key note contributes" if up["K-"] else "key side" if up["K+"] else "neither"), up


def layer(l):
    S = b4._G; P = S["P"]; out = {"layer": l}
    for p in ("P0", "P1"):
        H = {k: v[:, l] for k, v in S["h"][p].items()}; r, sc = {}, {}
        for k in NOTES:
            r[k], sc[k] = one(H[k] - H["N0"], P.g, P.folds, P.W)
        rd, up = reading(r); r["reading"], r["above_null95"] = rd, up
        r["differences"] = {f"{a}_minus_{b}": b3.diff(sc[a], sc[b], P.g, P.W) for a, b in (("K+", "K-"), ("K+", "Kn"), ("Kn", "K-"))}
        out[p] = r
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--out", default=os.path.join(b4.RES, "note_contributions_llama.json")); a = ap.parse_args(); t0 = time.time()
    P, st = b4.Problems(), b4.Store(); h = {p: {k: b4.stack(st, P, k, p) for k in NOTES + ["N0"]} for p in ("P0", "P1")}
    L = b4.pmap(layer, b4.LAYERS, a.procs, P=P, h=h); hl = L[b3.LAYER - 1]; assert hl["layer"] == b3.LAYER
    chk = {"shuffled95_le_0.60": max(hl[p][k]["shuffled"]["p95"] for p in ("P0", "P1") for k in NOTES) <= .6}
    pu.write_json({"layer16": hl, "by_layer": L, "reading_P0_layer16": hl["P0"]["reading"], "checks": chk, "config": b4.config(), "notes": [__doc__.strip(), "Read under P0. If K- - K0 is above its null, the reading is 'no-key note contributes' whatever K+ - K0 does (prereg)."]}, a.out)
    print(hl["P0"]["reading"], {k: (hl["P0"][k]["auroc"], hl["P0"][k]["data_subspace_null"]["p95"]) for k in NOTES}, chk, f"{time.time()-t0:.0f}s")
    if not all(chk.values()):
        raise SystemExit("STOP " + str(chk))


if __name__ == "__main__":
    main()
