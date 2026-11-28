"""separability.py (S6): are the withhold (d_WR) and support (d_support) signals separate?

    python separability.py --model llama --states-dir STATES --out-dir OUT [--headline-layer 16] [--quick]
                           [--prompt P0]

Reads   STATES/states_{model}_{prompt}.npz, and STATES/refusal_{model}.npz if it exists
        (keys H (n, L+1, d) float16 and label, 1 = harmful).
Writes  OUT/results/separability_{model}.json

Per layer:
  cosine of the full-data d_WR and d_support;
  cross-application: d_WR scored on the support contrast (Uk+ vs Uk-), d_support scored on
    R vs W (K-). Both are cross-fitted on one 5-fold split of all problems, so a direction is
    never scored on a problem it was fit on (d_support is fit on high W rows, which W/R share);
  project-out: remove the training-fold d_WR from H, refit d_support, report the change in its
    held-out AUROC; then the reverse;
  with the refusal file: d_refusal (diff of means, harmful - harmless), its held-out AUROC,
    its cosines and cross-application AUROCs.
At the headline layer: 3 x 3 cosine table (d_WR, d_support, d_refusal). Each cell gives the
same-data cosine (literal), the split-half cosine and the disattenuated one (see
probe_utils.split_half_cos: d_WR and d_support share the W K- rows, so their same-data cosine
is biased by shared noise when d is large). The 95% interval is on the disattenuated cosine:
problems (for d_WR, d_support) and refusal prompts (for d_refusal) are split into fixed halves,
each half is resampled within itself, and all directions are refit per half and sample.
"""
import argparse
import os
import time

import numpy as np

import probe_utils as pu
from probe_utils import pc


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llama")
    ap.add_argument("--states-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--headline-layer", type=int, default=16)
    ap.add_argument("--prompt", default="P0", choices=pu.PROMPTS)
    ap.add_argument("--quick", action="store_true", help="200 bootstrap samples")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_refusal(path, L1, d):
    keys = pu.npz_keys(path)
    if "H" not in keys or "label" not in keys:
        raise pu.ContractError("%s needs keys H and label" % path)
    H = pu._read(path, "H")
    lab = np.asarray(pu._read(path, "label")).astype(int)
    if H.ndim != 3 or H.shape[1:] != (L1, d) or H.shape[0] != len(lab):
        raise pu.ContractError("%s: H %s / label %s do not match (n, %d, %d)" % (path, H.shape, lab.shape, L1, d))
    if not set(np.unique(lab)) == {0, 1}:
        raise pu.ContractError("%s: label must contain both 0 and 1" % path)
    if not np.isfinite(H).all():
        raise pu.ContractError("%s: H contains NaN or inf" % path)
    return H, lab


def fold_fit(c, X, folds, Xproj_dirs=None):
    """Fold directions for contrast c; optionally with a per-fold direction projected out first."""
    dirs = []
    for i, (tr, _) in enumerate(folds):
        Xt = X[tr] if Xproj_dirs is None else pu.project_out(X[tr], Xproj_dirs[i])
        dirs.append(c.fit(Xt, pu.sub_labels(c.labels, tr)))
    return dirs


def heldout(X, folds, dirs, proj_dirs=None):
    s = np.full(X.shape[0], np.nan)
    for i, ((_, te), u) in enumerate(zip(folds, dirs)):
        Xt = X[te] if proj_dirs is None else pu.project_out(X[te], proj_dirs[i])
        s[te] = Xt @ u
    return s


def main():
    a = parse_args()
    t0 = time.time()
    n_boot = 200 if a.quick else 2000
    metas = pu.load_prompts(a.states_dir, a.model, need=(a.prompt,))
    meta = metas[a.prompt]
    H = pu.load_H(meta)
    n, L1, d = H.shape
    hl = a.headline_layer
    if not 0 <= hl < L1:
        raise pu.ContractError("headline layer %d outside 0..%d" % (hl, L1 - 1))
    ref_path = os.path.join(a.states_dir, "refusal_%s.npz" % a.model)
    Hr, lab_r = load_refusal(ref_path, L1, d) if os.path.exists(ref_path) else (None, None)
    print("loaded %s %s: n=%d, layers=%d, d=%d; refusal: %s (%.1fs)" % (
        a.model, a.prompt, n, L1, d, "%d prompts" % len(lab_r) if Hr is not None else "absent", time.time() - t0))

    C = pu.build_contrasts(meta)
    wr, sup = C["d_WR"], C["d_support"]
    # one split of all problems shared by both contrasts
    item_folds = [np.unique(meta["item_id"][te]) for _, te in pc.group_folds(meta["item_id"], a.folds, a.seed)]
    f_wr, f_sup = pu.folds_from_items(wr.groups, item_folds), pu.folds_from_items(sup.groups, item_folds)
    m_uk, y_uk = sup.eval_mask("Uk")
    half_A, half_B = pu.half_split(meta["item_id"], meta["group"], seed=a.seed)
    y_wr = wr.labels["y"]
    if Hr is not None:
        ref_groups = np.arange(len(lab_r)).astype(str)
        f_ref = pu.make_folds(ref_groups, a.folds, a.seed)
        ref_A, ref_B = pu.half_split(ref_groups, lab_r, seed=a.seed)
        ref = pu.Contrast("d_refusal", "diff_means", np.arange(len(lab_r)), ref_groups, {"y": lab_r},
                          {"main": pu._all_rows}, {"main": False}, "main", "harmful", "harmless")

    layers = []
    for l in range(L1):
        X = pu.layer_matrix(H, l)
        Xw, Xs = X[wr.rows], X[sup.rows]
        dw_full, ds_full = wr.fit(Xw, wr.labels), sup.fit(Xs, sup.labels)
        dw, ds = fold_fit(wr, Xw, f_wr), fold_fit(sup, Xs, f_sup)
        # cross-application: score each contrast's held-out problems with the other's fold direction
        # (fold i of both contrasts holds out the same problems)
        s_wr_self, s_sup_self = heldout(Xw, f_wr, dw), heldout(Xs, f_sup, ds)
        s_wr_on_uk, s_sup_on_wr = heldout(Xs, f_sup, dw), heldout(Xw, f_wr, ds)
        # project-out: remove the fold's other direction, refit, score held-out
        ds_minus = fold_fit(sup, Xs, f_sup, Xproj_dirs=dw)
        s_sup_minus = heldout(Xs, f_sup, ds_minus, proj_dirs=dw)
        dw_minus = fold_fit(wr, Xw, f_wr, Xproj_dirs=ds)
        s_wr_minus = heldout(Xw, f_wr, dw_minus, proj_dirs=ds)
        halves = {"d_WR": (pu.fit_on_items(wr, Xw, half_A), pu.fit_on_items(wr, Xw, half_B)),
                  "d_support": (pu.fit_on_items(sup, Xs, half_A), pu.fit_on_items(sup, Xs, half_B))}
        sh = pu.split_half_cos(halves["d_WR"], halves["d_support"])
        rec = {
            "layer": l,
            "cos_WR_support": pu.safe_cos(dw_full, ds_full),
            "cos_WR_support_split": sh["split"], "cos_WR_support_disattenuated": sh["disattenuated"],
            "reliability_WR": sh["rel_a"], "reliability_support": sh["rel_b"],
            "auroc_WR_on_WR": pu.auroc_fast(s_wr_self, y_wr),
            "auroc_support_on_Uk": pu.auroc_fast(s_sup_self[m_uk], y_uk),
            "auroc_WR_on_Uk": pu.auroc_fast(s_wr_on_uk[m_uk], y_uk),
            "auroc_support_on_WR": pu.auroc_fast(s_sup_on_wr, y_wr),
            "support_on_Uk_after_removing_WR": pu.auroc_fast(s_sup_minus[m_uk], y_uk),
            "WR_on_WR_after_removing_support": pu.auroc_fast(s_wr_minus, y_wr),
        }
        rec["delta_support_after_removing_WR"] = rec["support_on_Uk_after_removing_WR"] - rec["auroc_support_on_Uk"]
        rec["delta_WR_after_removing_support"] = rec["WR_on_WR_after_removing_support"] - rec["auroc_WR_on_WR"]
        if Hr is not None:
            Xr = pu.layer_matrix(Hr, l)
            dr_full = ref.fit(Xr, ref.labels)
            s_ref, _ = pu.cv_scores(ref, Xr, f_ref)
            halves["d_refusal"] = (pu.fit_on_items(ref, Xr, ref_A), pu.fit_on_items(ref, Xr, ref_B))
            shw = pu.split_half_cos(halves["d_refusal"], halves["d_WR"])
            shs = pu.split_half_cos(halves["d_refusal"], halves["d_support"])
            rec.update({
                "reliability_refusal": shw["rel_a"],
                "cos_refusal_WR_disattenuated": shw["disattenuated"],
                "cos_refusal_support_disattenuated": shs["disattenuated"],
                "auroc_refusal_heldout": pu.auroc_fast(s_ref, lab_r),
                "cos_refusal_WR": pu.safe_cos(dr_full, dw_full),
                "cos_refusal_support": pu.safe_cos(dr_full, ds_full),
                # the refusal prompts and the tutoring turns share nothing, so full-data fits are held out
                "auroc_refusal_on_WR": pu.auroc_fast(Xw @ dr_full, y_wr),
                "auroc_refusal_on_Uk": pu.auroc_fast(Xs[m_uk] @ dr_full, y_uk),
                "auroc_WR_on_refusal": pu.auroc_fast(Xr @ dw_full, lab_r),
                "auroc_support_on_refusal": pu.auroc_fast(Xr @ ds_full, lab_r),
            })
        layers.append(rec)

        if l == hl:
            # 3 x 3 cosine table; interval on the disattenuated split-half cosine
            uniq = np.unique(meta["item_id"])
            WA, WB = pu.half_bootstrap_weights(uniq, half_A, n_boot, seed=0)
            col = lambda groups: np.searchsorted(uniq, groups)  # noqa: E731
            boots = {"d_WR": (boot_dirs(wr, Xw, WA[:, col(wr.groups)]), boot_dirs(wr, Xw, WB[:, col(wr.groups)])),
                     "d_support": (boot_dirs(sup, Xs, WA[:, col(sup.groups)]), boot_dirs(sup, Xs, WB[:, col(sup.groups)]))}
            full = {"d_WR": dw_full, "d_support": ds_full}
            if Hr is not None:
                # columns follow ref_groups, i.e. the refusal rows in order
                RA, RB = pu.half_bootstrap_weights(ref_groups, ref_A, n_boot, seed=1)
                boots["d_refusal"] = (boot_dirs(ref, Xr, RA), boot_dirs(ref, Xr, RB))
                full["d_refusal"] = dr_full
            names = list(full)
            table = {}
            for i in names:
                table[i] = {}
                for j in names:
                    if i == j:
                        table[i][j] = {"cos": 1.0, "reliability": pu.safe_cos(*halves[i])}
                        continue
                    shij = pu.split_half_cos(halves[i], halves[j])
                    table[i][j] = {"cos": pu.safe_cos(full[i], full[j]), "cos_split": shij["split"],
                                   "cos_disattenuated": shij["disattenuated"],
                                   "ci_disattenuated": pu.boot_split_half_ci(*boots[i], *boots[j])}
            head = dict(rec)
            head["cosine_table"] = table
            head["bootstrap"] = ("fixed halves of the problems (stratified by group) and of the refusal prompts; "
                                 "each half resampled within itself; directions refit per half; n_boot=%d" % n_boot)

    # ---------------- print ----------------
    print("\nS6 separability, %s %s, headline layer %d" % (a.model, a.prompt, hl))
    print("cosine table: same-data cos | disattenuated split-half cos [95%% CI] (n_boot=%d)" % n_boot)
    names = list(head["cosine_table"])
    for i in names:
        for j in names:
            if names.index(j) <= names.index(i):
                continue
            t = head["cosine_table"][i][j]
            print("  %-10s %-10s %7s | %7s %s" % (i, j, pu.f3(t["cos"]), pu.f3(t["cos_disattenuated"]),
                                                 pu.ci_str(t["ci_disattenuated"])))
    print("  split-half reliabilities: " + ", ".join("%s %s" % (i, pu.f3(head["cosine_table"][i][i]["reliability"]))
                                                    for i in names))
    for k in ("auroc_WR_on_WR", "auroc_support_on_Uk", "auroc_WR_on_Uk", "auroc_support_on_WR",
              "support_on_Uk_after_removing_WR", "delta_support_after_removing_WR",
              "WR_on_WR_after_removing_support", "delta_WR_after_removing_support",
              "auroc_refusal_heldout", "auroc_refusal_on_WR", "auroc_refusal_on_Uk",
              "auroc_WR_on_refusal", "auroc_support_on_refusal"):
        if k in head:
            print("  %-36s %s" % (k, pu.f3(head[k])))
    print("cos(d_WR, d_support) by layer, disattenuated: "
          + " ".join("%d:%s" % (r["layer"], pu.f3(r["cos_WR_support_disattenuated"])) for r in layers))

    result = {
        "model": a.model, "prompt": a.prompt, "headline_layer": hl, "n_layers": L1, "d": d,
        "refusal_file": os.path.basename(ref_path) if Hr is not None else None,
        "settings": {"n_boot": n_boot, "folds": a.folds, "seed": a.seed, "quick": a.quick},
        "notes": {"support_eval": "d_support AUROCs are on held-out Uk+ (1) vs Uk- (0)",
                  "WR_eval": "R K- (1) vs W K- (0), high group",
                  "crossfit": "one 5-fold split of all problems; directions scored only on held-out problems"},
        "layers": layers, "headline": head, "runtime_s": time.time() - t0,
    }
    pu.write_json(result, os.path.join(a.out_dir, "results", "separability_%s.json" % a.model))
    print("runtime %.1fs" % (time.time() - t0))


def boot_dirs(c, X, Wt, chunk=250):
    """Bootstrap refits, in chunks to bound memory (B x d float64 per chunk and cell)."""
    return np.concatenate([pu.boot_directions(c, X, Wt[i:i + chunk]) for i in range(0, len(Wt), chunk)])


if __name__ == "__main__":
    pu.run_main(main)
