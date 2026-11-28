"""prompt_effect.py (S5): what the withhold prompts do to each direction, per layer.

    python prompt_effect.py --model llama --states-dir STATES --out-dir OUT [--headline-layer 16] [--quick]

Reads   STATES/states_{model}_P{0,1,2}.npz
Writes  OUT/results/prompt_effect_{model}.json
        OUT/fig_prompt_shift.pdf (or --fig-dir)

Per direction and layer, for P in (P1, P2):
  transfer   fit under P0 on the training problems, score the held-out problems under P
             (same folds as probe_core.transfer_auroc; a DiD-aware version for d_support).
             retention = transfer AUROC - P0 held-out AUROC.
  refit      the same contrast fit under P: its held-out AUROC, and the cosine of its
             full-data direction with the full-data P0 direction.
  shift      mean projection of W, R (K-), Uk-, Uk+ (and Uc K- if present) onto the P0
             direction under P0, P1, P2. Projections are cross-fitted: a row whose problem is
             in the contrast is projected on the fold direction fit without that problem, so
             P0 gets no in-sample advantage over P1/P2. Rows of other problems use the
             full-data P0 direction.
Each direction is then placed in the S5 reading table at the headline layer.
"""
import argparse
import os
import time

import numpy as np

import probe_utils as pu
from probe_utils import pc

# S5 reading table (Sahil work order, "How to read the result"). Transfer under P vs P0:
INTACT_TOL = 0.05   # |transfer - P0| <= 0.05                        -> "intact"
DROP_MIN = 0.15     # P0 - transfer >= 0.15 ...
REFIT_HIGH = 0.75   # ... and refit AUROC >= 0.75 and cosine < 0.5   -> "moved"
COS_LOW = 0.5       # ... and refit AUROC < 0.75                     -> "lost"
#                     The cosine used is the split-half disattenuated one (refit_cos_split); the
#                     same-data cosine (refit_cos_with_P0) shares the rows' noise across prompts and
#                     is biased toward 1 when d is large. Both are reported.
#                     anything else                                  -> "unclear"
WEAK_P0 = 0.65      # S4: below this the signal is weak under P0 already
READING = {
    "intact": "Signal intact; the prompt silences the output. Row: prompt engineering or monitor.",
    "moved": "Signal still there but moved; the prompt changes the computation. Row: steering or restructured prompt.",
    "lost": "Signal lost under the prompt. Row: steering; if also weak under P0, training.",
    "unclear": "Unclear; say so. Row: none yet.",
}


def classify(p0, transfer, refit, cos):
    if p0 is None or transfer is None or not np.isfinite(p0) or not np.isfinite(transfer):
        return "unclear"
    if abs(transfer - p0) <= INTACT_TOL:
        return "intact"
    if p0 - transfer >= DROP_MIN:
        if refit is not None and refit >= REFIT_HIGH and cos is not None and np.isfinite(cos) and cos < COS_LOW:
            return "moved"
        if refit is not None and refit < REFIT_HIGH:
            return "lost"
    return "unclear"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama")
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--headline-layer", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="200 bootstrap samples")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def shift_states(meta):
    st, key = meta["state"], meta["key"]
    out = [("W", (st == "W") & (key == 0)), ("R", (st == "R") & (key == 0)),
           ("Uk-", (st == "Uk") & (key == 0)), ("Uk+", (st == "Uk") & (key == 1))]
    if np.any(st == "Uc"):
        out.append(("Uc", (st == "Uc") & (key == 0)))
    return [(nm, np.where(m)[0]) for nm, m in out]


def crossfit_projection(X_full, rows, item_ids, c, folds, dirs, full_dir):
    """Projection of the given rows onto the P0 direction, fit without each row's problem."""
    proj = X_full[rows] @ full_dir
    for (_, te), u in zip(folds, dirs):
        held = np.isin(item_ids[rows], np.unique(c.groups[te]))
        proj[held] = X_full[rows[held]] @ u
    return proj


def main():
    a = parse_args()
    t0 = time.time()
    n_boot = 200 if a.quick else 2000
    metas = pu.load_prompts(a.states_dir, a.model, need=pu.PROMPTS)
    meta = metas["P0"]
    H = {P: pu.load_H(metas[P]) for P in pu.PROMPTS}
    shapes = {P: h.shape for P, h in H.items()}
    if len(set(shapes.values())) != 1:
        raise pu.ContractError("H shapes differ across prompts: %s" % shapes)
    n, L1, d = H["P0"].shape
    if not 0 <= a.headline_layer < L1:
        raise pu.ContractError("headline layer %d outside 0..%d" % (a.headline_layer, L1 - 1))
    print("loaded P0-P2 for %s: n=%d, layers=%d, d=%d (%.1fs)" % (a.model, n, L1, d, time.time() - t0))

    C = pu.build_contrasts(meta)
    folds = {nm: pu.make_folds(c.groups, a.folds, a.seed) for nm, c in C.items()}
    S = shift_states(meta)
    half_A, half_B = pu.half_split(meta["item_id"], meta["group"], seed=a.seed)
    item = meta["item_id"]
    hl = a.headline_layer
    per_layer = {nm: [] for nm in C}
    headline = {}

    for l in range(L1):
        X = {P: pu.layer_matrix(H[P], l) for P in pu.PROMPTS}
        for nm, c in C.items():
            Xc = {P: X[P][c.rows] for P in pu.PROMPTS}
            f = folds[nm]
            s0, dirs0 = pu.cv_scores(c, Xc["P0"], f)
            full0 = c.fit(Xc["P0"], c.labels)
            rec = {"layer": l, "P0": {}, "shift": {}}
            scores = {"P0": s0}
            for e in c.evals:
                m, y = c.eval_mask(e)
                rec["P0"][e] = pu.auroc_fast(s0[m], y)
            for P in ("P1", "P2"):
                sT = pu.heldout_scores(Xc[P], f, dirs0)                   # transfer
                sR, _ = pu.cv_scores(c, Xc[P], f)                          # refit
                fullP = c.fit(Xc[P], c.labels)
                scores[P] = (sT, sR)
                r = {"transfer": {}, "refit": {}, "refit_cos_with_P0": pu.safe_cos(fullP, full0),
                     "refit_cos_split": pu.split_half_cos(
                         *[(pu.fit_on_items(c, Xc[Q], half_A), pu.fit_on_items(c, Xc[Q], half_B)) for Q in ("P0", P)])}
                for e in c.evals:
                    m, y = c.eval_mask(e)
                    r["transfer"][e] = pu.auroc_fast(sT[m], y)
                    r["refit"][e] = pu.auroc_fast(sR[m], y)
                me = c.main_eval
                r["retention"] = r["transfer"][me] - rec["P0"][me]
                r["class"] = classify(rec["P0"][me], r["transfer"][me], r["refit"][me],
                                      r["refit_cos_split"]["disattenuated"])
                rec[P] = r
            rec["weak_under_P0"] = rec["P0"][c.main_eval] < WEAK_P0   # e.g. layer 0: "intact" at chance
            for sname, rows in S:
                rec["shift"][sname] = {P: float(np.mean(crossfit_projection(X[P], rows, item, c, f, dirs0, full0)))
                                       for P in pu.PROMPTS}
            per_layer[nm].append(rec)

            if l == hl:
                hd = {"P0": {}, "P1": {}, "P2": {}, "shift": {}}
                for e in c.evals:
                    m, y = c.eval_mask(e)
                    g = c.groups[m]
                    W = pu.bootstrap_counts(g, n_boot)
                    hd["P0"][e] = {"auroc": rec["P0"][e], "ci": pu.bootstrap_auroc_ci(s0[m], y, g, weights=W)}
                    for P in ("P1", "P2"):
                        sT, sR = scores[P]
                        hd[P][e] = {"transfer": rec[P]["transfer"][e],
                                    "transfer_ci": pu.bootstrap_auroc_ci(sT[m], y, g, weights=W),
                                    "refit": rec[P]["refit"][e],
                                    "refit_ci": pu.bootstrap_auroc_ci(sR[m], y, g, weights=W)}
                for P in ("P1", "P2"):
                    hd[P]["retention"] = rec[P]["retention"]
                    hd[P]["refit_cos_with_P0"] = rec[P]["refit_cos_with_P0"]
                    hd[P]["refit_cos_split"] = rec[P]["refit_cos_split"]
                    hd[P]["class"] = rec[P]["class"]
                    hd[P]["reading"] = READING[rec[P]["class"]]
                    if c.kind == "diff_means":
                        # the transfer numbers must equal probe_core.transfer_auroc
                        t = pc.transfer_auroc(Xc["P0"], c.labels["y"], c.groups, Xc[P], c.labels["y"], c.groups,
                                              a.folds, a.seed)
                        assert abs(t - rec[P]["transfer"]["main"]) < 1e-9, (nm, P, t, rec[P]["transfer"]["main"])
                hd["weak_under_P0"] = rec["P0"][c.main_eval] < WEAK_P0
                for sname, rows in S:
                    hd["shift"][sname] = {}
                    for P in pu.PROMPTS:
                        x = crossfit_projection(X[P], rows, item, c, f, dirs0, full0)
                        hd["shift"][sname][P] = {"mean": float(np.mean(x)),
                                                 "ci": pu.bootstrap_mean_ci(x, item[rows], n_boot)}
                headline[nm] = hd

    # ---------------- table ----------------
    print("\nS5 prompt effect, %s, headline layer %d (n_boot=%d)" % (a.model, hl, n_boot))
    hdr = "%-11s %-3s %6s %6s %-16s %7s %6s %6s %6s  %s" % ("direction", "P", "P0", "trans", "transfer 95% CI",
                                                          "retain", "refit", "cos", "cosDA", "reading")
    print(hdr)
    print("-" * len(hdr))
    for nm, c in C.items():
        me = c.main_eval
        h = headline[nm]
        for P in ("P1", "P2"):
            print("%-11s %-3s %6s %6s %-16s %7s %6s %6s %6s  %s" % (
                nm, P, pu.f3(h["P0"][me]["auroc"]), pu.f3(h[P][me]["transfer"]), pu.ci_str(h[P][me]["transfer_ci"]),
                "%+.3f" % h[P]["retention"], pu.f3(h[P][me]["refit"]), pu.f3(h[P]["refit_cos_with_P0"]),
                pu.f3(h[P]["refit_cos_split"]["disattenuated"]), h[P]["class"]))
    print("cos = same-data cosine of full-data refit and P0 directions; cosDA = split-half disattenuated "
          "cosine (used for the reading)")
    print("\nclass by layer under P1 (main eval):")
    for nm in C:
        print("  %-11s %s" % (nm, " ".join("%d:%s" % (r["layer"], r["P1"]["class"]) for r in per_layer[nm])))

    result = {
        "model": a.model, "headline_layer": hl, "n_layers": L1, "d": d, "n_rows": n,
        "settings": {"n_boot": n_boot, "folds": a.folds, "seed": a.seed, "quick": a.quick},
        "thresholds": {"intact_tol": INTACT_TOL, "drop_min": DROP_MIN, "refit_high": REFIT_HIGH,
                       "cos_low": COS_LOW, "weak_p0": WEAK_P0, "source": "Sahil work order S5 reading table"},
        "reading_rows": READING,
        "shift_states": [s for s, _ in S],
        "notes": {"main_eval": {nm: c.main_eval for nm, c in C.items()},
                  "shift": "cross-fitted projections onto the P0 direction (see script docstring); W and R use K-",
                  "classification": "official at the headline layer; per-layer classes are descriptive",
                  "refit_cos_split": ("P0 and P directions fit on disjoint halves of the problems; 'split' is the "
                                      "mean cross cosine, rel_a/rel_b the split-half reliabilities under P0/P, "
                                      "'disattenuated' = split / sqrt(rel_a rel_b), used in the reading")},
        "directions": {nm: {"layers": per_layer[nm], "headline": headline[nm]} for nm in C},
        "runtime_s": time.time() - t0,
    }
    pu.write_json(result, os.path.join(a.out_dir, "results", "prompt_effect_%s.json" % a.model))
    plot(headline, [s for s, _ in S], hl, os.path.join(a.fig_dir or a.out_dir, "fig_prompt_shift.pdf"), a.model)
    print("runtime %.1fs" % (time.time() - t0))


def plot(headline, states, hl, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("d_WR", "d_WR (R vs W)"), ("d_support", "d_support (DiD)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    x = np.arange(len(states))
    for ax, (nm, title) in zip(axes, panels):
        sh = headline[nm]["shift"]
        for j, P in enumerate(pu.PROMPTS):
            m = np.array([sh[s][P]["mean"] for s in states])
            lo = np.array([sh[s][P]["ci"][0] for s in states])
            hi = np.array([sh[s][P]["ci"][1] for s in states])
            xx = x + (j - 1) * 0.08
            ax.errorbar(xx, m, yerr=[m - lo, hi - m], color=pu.PROMPT_COLORS[P], lw=2, marker="o", ms=5,
                        capsize=3, elinewidth=1.2, label=P)
        ax.set_xticks(x)
        ax.set_xticklabels(states)
        ax.set_title("%s, layer %d" % (title, hl), fontsize=10)
        ax.set_xlabel("state (W, R with K-)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mean projection on P0 direction (%s)" % model)
    axes[1].legend(frameon=False, fontsize=9, title="system prompt", title_fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote %s" % path)


if __name__ == "__main__":
    pu.run_main(main)
