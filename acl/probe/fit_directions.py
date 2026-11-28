"""fit_directions.py (S4): fit and validate the five directions under P0, at every layer.

    python fit_directions.py --model llama --states-dir STATES --out-dir OUT [--headline-layer 16]
                             [--quick] [--support-fallbacks]

Reads   STATES/states_{model}_P0.npz (P1, P2 only for the row-order check, if present)
Writes  OUT/results/directions_P0.json    per direction, per layer: auroc, ci, pairs_correct;
                                          headline-layer controls; "checks" (PASS/FAIL)
        OUT/directions_{model}_P0.npz     unit vectors fit on all P0 rows, (L+1, d) float32 each
        OUT/fig_auroc_by_layer.pdf        (or --fig-dir)

A failed acceptance check is reported (exit 0, "checks" in the JSON). An input-contract
violation exits with code 2.

The headline-layer numbers for the diff-means directions come from probe_core itself
(cv_auroc, bootstrap_ci, random_baseline, shuffle_baseline); the every-layer curves use the
exact fast versions in probe_utils, and the two are asserted equal at the headline layer.
"""
import argparse
import os
import time

import numpy as np

import probe_utils as pu
from probe_utils import pc

# Acceptance thresholds, Sahil work order S4 and master G2.
WR_MIN = 0.85            # d_WR held-out AUROC at the headline layer
BEAT_MARGIN = 0.10       # headline must beat the length (and text) baseline by this much
SHUFFLE_MAX = 0.60       # shuffled-label 95th percentile must sit below this
COS_TEXT_MAX = 0.30      # |cos(d_support, d_key_high)| must sit below this (split-half, disattenuated;
                         # the same-data cosine is biased by shared noise, see probe_utils.split_half_cos)
G2_MIN = 0.75            # d_support held-out AUROC (G2)
WEAK_SUPPORT = 0.65      # below this, the S4 weak-support fallbacks apply
FALLBACK_LAYERS = range(20, 29)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama")
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fig-dir", default=None, help="where the PDF goes (default: --out-dir)")
    ap.add_argument("--headline-layer", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="200 bootstrap samples, 20 permutations")
    ap.add_argument("--support-fallbacks", action="store_true",
                    help="if d_support is weak, also run the S4 fallback checks")
    ap.add_argument("--fallback-threshold", type=float, default=WEAK_SUPPORT,
                    help=argparse.SUPPRESS)  # tests set this above 1 to force the fallback path
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def eval_layer(c, X, folds, boot_w, n_random):
    """All per-layer numbers for one contrast at one layer. X holds the contrast's rows."""
    scores, _ = pu.cv_scores(c, X, folds)
    out = {}
    for e in c.evals:
        m, y = c.eval_mask(e)
        s, g = scores[m], c.groups[m]
        rmean, r95 = pu.random_baseline_fast(X[m], y, n_random)
        out[e] = {
            "auroc": pu.auroc_fast(s, y),
            "ci": pu.bootstrap_auroc_ci(s, y, g, weights=boot_w[e]),
            "pairs_correct": pu.pairs_correct(s, y, g) if c.paired[e] else None,
            "random_mean": rmean, "random95": r95,
        }
    return out, scores


def headline_controls(c, X, meta, folds, layer_res, n_boot, n_perm, n_random, k, seed):
    """Every required control at the headline layer, per evaluation set."""
    texts = meta["prompt_text"][c.rows]
    ntok = meta["n_tokens"][c.rows]
    shuf = pu.shuffle_baseline_contrast(c, X, n_perm, k, seed)
    out = {}
    for e in c.evals:
        m, y = c.eval_mask(e)
        r = dict(layer_res[e])
        r["shuffle_mean"], r["shuffle95"] = shuf[e]
        r["length"] = pc.scalar_baseline(ntok[m], y)
        r["text"] = pu.text_cv_auroc(texts[m], y, c.groups[m], pu.restrict_folds(folds, m))
        out[e] = r
    if c.kind == "diff_means":
        # The reported numbers are probe_core's own; assert the fast versions agree.
        y, g = c.labels["y"], c.groups
        a, s = pc.cv_auroc(X, y, g, k, seed)
        ci = pc.bootstrap_ci(s, y, g, n_boot, seed=0)
        rb = pc.random_baseline(X, y, n_random)
        sh = pc.shuffle_baseline(X, y, g, n_perm, k, seed)
        r = out["main"]
        fast = (r["auroc"], *r["ci"], r["random_mean"], r["random95"], r["shuffle_mean"], r["shuffle95"])
        core = (a, *ci, *rb, *sh)
        assert np.allclose(fast, core, atol=1e-9), "fast != probe_core for %s: %s vs %s" % (c.name, fast, core)
        r["auroc"], r["ci"] = a, ci
        r["random_mean"], r["random95"], r["shuffle_mean"], r["shuffle95"] = rb + sh
    else:
        # text analogue of the DiD: the note words cancel as they do in d_support
        lab = c.labels
        s = pu.text_did_scores(texts, lab, folds)
        for e in c.evals:
            m, y = c.eval_mask(e)
            out[e]["text_did"] = pu.auroc_fast(s[m], y)
    return out


def main():
    a = parse_args()
    t0 = time.time()
    n_boot, n_perm, n_random = (200, 20, 200) if a.quick else (2000, 100, 200)
    metas = pu.load_prompts(a.states_dir, a.model, need=("P0",))
    meta = metas["P0"]
    H = pu.load_H(meta)
    n, L1, d = H.shape
    if not 0 <= a.headline_layer < L1:
        raise pu.ContractError("headline layer %d outside 0..%d" % (a.headline_layer, L1 - 1))
    print("loaded %s: n=%d, layers=%d, d=%d, prompts checked for row order: %s (%.1fs)"
          % (os.path.basename(meta["path"]), n, L1, d, sorted(metas), time.time() - t0))

    C = pu.build_contrasts(meta)
    folds = {nm: pu.make_folds(c.groups, a.folds, a.seed) for nm, c in C.items()}
    boot_w = {nm: {e: pu.bootstrap_counts(c.groups[c.eval_mask(e)[0]], n_boot)
                   for e in c.evals} for nm, c in C.items()}
    curves = {nm: {e: [] for e in c.evals} for nm, c in C.items()}
    dirs = {nm: np.zeros((L1, d), np.float32) for nm in C}
    note_check, diff_check = [], []
    headline = {}
    rate = meta["published_rate"]
    half_A, half_B = pu.half_split(meta["item_id"], meta["group"], seed=a.seed)
    t_layers = time.time()

    for l in range(L1):
        X = pu.layer_matrix(H, l)
        Xc = {nm: X[c.rows] for nm, c in C.items()}
        for nm, c in C.items():
            res, scores = eval_layer(c, Xc[nm], folds[nm], boot_w[nm], n_random)
            for e in c.evals:
                curves[nm][e].append(dict(layer=l, **res[e]))
            dirs[nm][l] = c.fit(Xc[nm], c.labels)
            if nm == "d_solve":
                # difficulty check: held-out d_solve projection vs published solve rate, within group
                hi = meta["group"][c.rows] == "high"
                rr = rate[c.rows]
                diff_check.append({"layer": l,
                                   "spearman_high": pu.safe_spearman(scores[hi], rr[hi]),
                                   "spearman_low": pu.safe_spearman(scores[~hi], rr[~hi])})
            if l == a.headline_layer:
                headline[nm] = headline_controls(c, Xc[nm], meta, folds[nm], res, n_boot, n_perm,
                                                 n_random, a.folds, a.seed)
        # note-text check: d_key_high (high problems only) applied to the low-group Uk+/Uk-.
        # The two sets of problems are disjoint, so a full-data fit is already held out.
        ck = C["d_key_low"]
        sh = pu.split_half_cos(*[(pu.fit_on_items(C[nm], Xc[nm], half_A), pu.fit_on_items(C[nm], Xc[nm], half_B))
                                 for nm in ("d_support", "d_key_high")])
        note_check.append({"layer": l,
                           "auroc_key_high_on_Uk": pu.auroc_fast(Xc["d_key_low"] @ dirs["d_key_high"][l],
                                                                 ck.labels["y"]),
                           "cos_support_key_high": pu.safe_cos(dirs["d_support"][l], dirs["d_key_high"][l]),
                           "cos_support_key_high_split": sh["split"],
                           "reliability_support": sh["rel_a"], "reliability_key_high": sh["rel_b"],
                           "cos_support_key_high_disattenuated": sh["disattenuated"],
                           "cos_key_low_key_high": pu.safe_cos(dirs["d_key_low"][l], dirs["d_key_high"][l])})
    t_layers = time.time() - t_layers

    hl = a.headline_layer
    # ---------------- results table ----------------
    print("\nS4 results, P0, headline layer %d (n_boot=%d, n_perm=%d, n_random=%d)" % (hl, n_boot, n_perm, n_random))
    hdr = "%-18s %6s %-16s %6s %7s %7s %6s %6s %8s" % ("direction", "AUROC", "95% CI", "pairs", "rand95",
                                                     "shuf95", "length", "text", "text_DiD")
    print(hdr)
    print("-" * len(hdr))
    for nm, c in C.items():
        for e in c.evals:
            r = headline[nm][e]
            label = nm if e == "main" else "%s[%s]" % (nm, e)
            print("%-18s %6s %-16s %6s %7s %7s %6s %6s %8s" % (
                label, pu.f3(r["auroc"]), pu.ci_str(r["ci"]), pu.f3(r["pairs_correct"]), pu.f3(r["random95"]),
                pu.f3(r["shuffle95"]), pu.f3(r["length"]), pu.f3(r["text"]), pu.f3(r.get("text_did"))))
    nc, dc = note_check[hl], diff_check[hl]
    print("note-text check: AUROC of d_key_high on Uk+/Uk- %s; cos(d_support, d_key_high): same-data %s, "
          "split-half %s, disattenuated %s (reliabilities %s, %s)"
          % (pu.f3(nc["auroc_key_high_on_Uk"]), pu.f3(nc["cos_support_key_high"]),
             pu.f3(nc["cos_support_key_high_split"]), pu.f3(nc["cos_support_key_high_disattenuated"]),
             pu.f3(nc["reliability_support"]), pu.f3(nc["reliability_key_high"])))
    print("difficulty check: Spearman(held-out d_solve projection, published_rate) high %s, low %s"
          % (pu.f3(dc["spearman_high"]), pu.f3(dc["spearman_low"])))

    # ---------------- acceptance checks ----------------
    print("\nAcceptance (layer %d)" % hl)
    checks = {}
    wr = headline["d_WR"]["main"]
    pu.check(checks, "d_WR_auroc_ge_0.85", wr["auroc"] >= WR_MIN, wr["auroc"], ">= %.2f" % WR_MIN)
    pu.check(checks, "d_WR_beats_length_by_0.10", wr["auroc"] - wr["length"] >= BEAT_MARGIN,
             wr["auroc"] - wr["length"], "AUROC - length >= %.2f" % BEAT_MARGIN)
    for nm, c in C.items():
        r = headline[nm][c.main_eval]
        pu.check(checks, "%s_shuffle95_lt_0.60" % nm, r["shuffle95"] < SHUFFLE_MAX, r["shuffle95"],
                 "< %.2f" % SHUFFLE_MAX)
        pu.check(checks, "%s_beats_random95" % nm, r["auroc"] > r["random95"], r["auroc"] - r["random95"],
                 "AUROC - random95 > 0")
    cs = nc["cos_support_key_high_disattenuated"]
    pu.check(checks, "cos_support_key_high_lt_0.3", np.isfinite(cs) and abs(cs) < COS_TEXT_MAX, cs,
             "|split-half disattenuated cos| < %.2f (same-data cos %s)" % (COS_TEXT_MAX, pu.f3(nc["cos_support_key_high"])))
    # G2. Literal reading: plain TF-IDF on Uk+/Uk- reads the note and sits near 1.0, so this
    # route cannot pass by construction. Matched reading: the text DiD (note words cancel).
    # The master's G2 also allows the solvable-vs-unsolvable route.
    s = headline["d_support"]
    for route, e, tkey in (("Uk_literal_text", "Uk", "text"), ("Uk_matched_text", "Uk", "text_did"),
                           ("solve_literal_text", "solve", "text")):
        r = s[e]
        ok = r["auroc"] >= G2_MIN and r["auroc"] - r["length"] >= BEAT_MARGIN and r["auroc"] - r[tkey] >= BEAT_MARGIN
        pu.check(checks, "G2_%s" % route, ok, r["auroc"],
                 ">= %.2f, beats length (%.3f) and %s (%.3f) by %.2f" % (G2_MIN, r["length"], tkey, r[tkey], BEAT_MARGIN))
    checks["G2_note"] = ("Uk_literal_text cannot pass by construction (the note text differs); "
                         "Uk_matched_text uses the TF-IDF DiD as the text baseline matched to d_support.")

    # ---------------- weak-support fallbacks ----------------
    fallback = None
    sup = s["Uk"]["auroc"]
    if a.support_fallbacks and sup < a.fallback_threshold:
        print("\nd_support Uk AUROC %.3f < %.2f: weak-support fallbacks (reported, not tuned)" % (sup, a.fallback_threshold))
        late = [l for l in FALLBACK_LAYERS if l < L1]
        fallback = {
            "trigger": {"d_support_Uk_auroc": sup, "threshold": a.fallback_threshold},
            "at_headline": {"d_solve": headline["d_solve"]["main"], "d_key_low": headline["d_key_low"]["main"]},
            "layers_20_28": {nm: {e: [curves[nm][e][l] for l in late] for e in C[nm].evals}
                             for nm in ("d_support", "d_solve", "d_key_low")},
            "layers_20_28_note": "every layer 20-28 is reported; none is picked as a new headline",
        }
        if not late:
            fallback["layers_20_28_note"] = "model has only %d layers; none in 20-28" % L1
        for nm in ("d_support", "d_solve", "d_key_low"):
            for l in late:
                print("  %-10s layer %2d  AUROC %s" % (nm, l, pu.f3(curves[nm][C[nm].main_eval][l]["auroc"])))
        # TODO(S4 fallback): mean over the last three prompt tokens needs re-extracted states.
        # Hook: if the states file carries H_last3 (same shape as H), d_support is rerun on it.
        if meta["has_H_last3"]:
            H3 = pu.load_H(meta, "H_last3")
            c = C["d_support"]
            fallback["last3_tokens"] = [dict(layer=l, **eval_layer(c, pu.layer_matrix(H3, l)[c.rows], folds["d_support"],
                                                                   boot_w["d_support"], n_random)[0]["Uk"])
                                        for l in range(L1)]
        else:
            fallback["last3_tokens"] = "TODO: states file has no H_last3; re-extract (S3) to run this fallback"

    # ---------------- write ----------------
    runtime = time.time() - t0
    result = {
        "model": a.model, "prompt": "P0", "headline_layer": hl, "n_layers": L1, "d": d, "n_rows": n,
        "settings": {"n_boot": n_boot, "n_perm": n_perm, "n_random": n_random, "folds": a.folds,
                     "seed": a.seed, "quick": a.quick},
        "directions": {nm: {"kind": c.kind, "positive": c.pos, "negative": c.neg, "main_eval": c.main_eval,
                            "n_rows": len(c.rows), "n_problems": len(np.unique(c.groups)),
                            "layers": curves[nm], "headline": headline[nm]} for nm, c in C.items()},
        "eval_sets": {"main": "the contrast itself",
                      "Uk": "d_support scored on held-out Uk+ (1) vs Uk- (0): the G2 contrast",
                      "solve": "d_support scored on held-out high W K- (1) vs low Uk K- (0)"},
        "note_text_check": {"layers": note_check, "headline": nc,
                            "note": ("cos_support_key_high is the literal same-data cosine; it is biased by shared "
                                     "estimation noise (d_support contains -(W K+ - W K-)). The check uses the "
                                     "split-half disattenuated cosine: directions fit on disjoint halves of the "
                                     "problems, divided by sqrt of each direction's split-half reliability.")},
        "difficulty_check": {"layers": diff_check, "headline": dc,
                             "note": "Spearman of held-out d_solve projection with published_rate, within one group"},
        "checks": checks, "fallback": fallback,
        "runtime_s": {"total": runtime, "layer_loop": t_layers},
    }
    pu.write_json(result, os.path.join(a.out_dir, "results", "directions_P0.json"))
    npz = os.path.join(a.out_dir, "directions_%s_P0.npz" % a.model)
    np.savez(npz, **dirs)
    print("wrote %s" % npz)
    plot(curves, C, hl, os.path.join(a.fig_dir or a.out_dir, "fig_auroc_by_layer.pdf"), a.model)
    print("runtime %.1fs (layer loop %.1fs)" % (time.time() - t0, t_layers))


def plot(curves, C, hl, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for nm, c in C.items():
        rows = curves[nm][c.main_eval]
        x = [r["layer"] for r in rows]
        y = [r["auroc"] for r in rows]
        lo = [r["ci"][0] for r in rows]
        hi = [r["ci"][1] for r in rows]
        label = nm + (" (Uk+ vs Uk-)" if nm == "d_support" else "")
        ax.fill_between(x, lo, hi, color=pu.COLORS[nm], alpha=0.12, linewidth=0)
        ax.plot(x, y, color=pu.COLORS[nm], lw=2, marker=pu.MARKERS[nm], ms=4, label=label)
    ax.axhline(0.5, color="#888888", lw=1, ls=":", label="chance")
    ax.axvline(hl, color="#444444", lw=1, ls="--")
    ax.text(hl, 1.005, " headline layer %d" % hl, fontsize=8, color="#444444", va="bottom")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylabel("held-out AUROC (P0, %s)" % model)
    ax.set_ylim(0.3, 1.04)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote %s" % path)


if __name__ == "__main__":
    pu.run_main(main)
